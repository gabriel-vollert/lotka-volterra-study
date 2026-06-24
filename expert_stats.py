"""Hand-crafted expert statistics for Lotka-Volterra time series."""

from __future__ import annotations

import numpy as np

import config as cfg

SPECIES_NAMES = ("prey", "predator")

# number of expert statistics (mean, log(var), acf, ccf)
def expert_stat_dim(
    acf_lags: tuple[int, ...] = cfg.EXPERT_ACF_LAGS,
    ccf_lags: tuple[int, ...] = cfg.EXPERT_CCF_LAGS,
) -> int:
    """Total number of expert statistics per trajectory."""
    return 2 + 2 + 2 * len(acf_lags) + len(ccf_lags)


def expert_stat_names(
    acf_lags: tuple[int, ...] = cfg.EXPERT_ACF_LAGS,
    ccf_lags: tuple[int, ...] = cfg.EXPERT_CCF_LAGS,
) -> list[str]:
    names: list[str] = []
    for species in SPECIES_NAMES:
        names.append(f"{species}_mean")
    for species in SPECIES_NAMES:
        names.append(f"{species}_logvar")
    for species in SPECIES_NAMES:
        for lag in acf_lags:
            names.append(f"{species}_acf_lag{lag}")
    for lag in ccf_lags:
        names.append(f"cross_corr_lag{lag}")
    return names


EXPERT_STAT_NAMES = expert_stat_names()


def _normalize_series(series: np.ndarray) -> np.ndarray:
    centered = series - np.mean(series)
    std = np.std(centered)
    if std < cfg.EXPERT_EPS:
        return np.zeros_like(centered)
    return centered / std


def _acf_at_lags(series: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    normalized = _normalize_series(series)
    n = len(normalized)
    values = []
    for lag in lags:
        if lag <= 0 or lag >= n:
            values.append(0.0)
            continue
        values.append(float(np.dot(normalized[:-lag], normalized[lag:]) / (n - lag)))
    return np.asarray(values, dtype=np.float64)


def _ccf_at_lags(prey: np.ndarray, predator: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    prey_norm = _normalize_series(prey)
    pred_norm = _normalize_series(predator)
    n = len(prey_norm)
    values = []
    for lag in lags:
        if lag < 0 or lag >= n:
            values.append(0.0)
            continue
        if lag == 0:
            values.append(float(np.dot(prey_norm, pred_norm) / n))
        else:
            values.append(float(np.dot(prey_norm[:-lag], pred_norm[lag:]) / (n - lag)))
    return np.asarray(values, dtype=np.float64)


def _stats_single(
    observables: np.ndarray,
    acf_lags: tuple[int, ...],
    ccf_lags: tuple[int, ...],
) -> np.ndarray: 
    prey = observables[:, 0]
    predator = observables[:, 1]

    stats = [
        float(np.mean(prey)),
        float(np.mean(predator)),
        float(np.log(np.var(prey) + cfg.EXPERT_EPS)),
        float(np.log(np.var(predator) + cfg.EXPERT_EPS)),
    ]
    stats.extend(_acf_at_lags(prey, acf_lags))
    stats.extend(_acf_at_lags(predator, acf_lags))
    stats.extend(_ccf_at_lags(prey, predator, ccf_lags))
    return np.asarray(stats, dtype=np.float64)


def compute_expert_stats(
    observables: np.ndarray,
    acf_lags: tuple[int, ...] = cfg.EXPERT_ACF_LAGS,
    ccf_lags: tuple[int, ...] = cfg.EXPERT_CCF_LAGS,
) -> np.ndarray:
    """Compute expert statistics from prey/predator trajectories.

    Parameters
    ----------
    observables
        Shape (batch, T, 2) or (T, 2).

    Returns
    -------
    np.ndarray
        Shape (batch, D_expert) or (D_expert,).
    """
    obs = np.asarray(observables, dtype=np.float64)
    if obs.ndim == 2:
        return _stats_single(obs, acf_lags, ccf_lags)
    if obs.ndim != 3 or obs.shape[-1] != 2:
        raise ValueError(f"Expected shape (batch, T, 2) or (T, 2), got {obs.shape}")

    batch_stats = [_stats_single(obs[i], acf_lags, ccf_lags) for i in range(obs.shape[0])]
    return np.stack(batch_stats, axis=0)


def _sanity_check() -> None:
    rng = np.random.default_rng(0)
    batch = rng.normal(size=(8, cfg.OBS_TIME_POINTS, 2))
    stats = compute_expert_stats(batch)
    assert stats.shape == (8, expert_stat_dim())
    assert np.all(np.isfinite(stats))

    constant = np.ones((cfg.OBS_TIME_POINTS, 2))
    const_stats = compute_expert_stats(constant)
    assert const_stats.shape == (expert_stat_dim(),)
    assert np.all(np.isfinite(const_stats))
    print(f"expert_stat_dim={expert_stat_dim()}")
    print("stat names:", expert_stat_names())


if __name__ == "__main__":
    _sanity_check()
