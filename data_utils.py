"""Dataset generation and loading for fair cross-arm comparison."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import config as cfg
from expert_stats import compute_expert_stats

# inherit from the LotkaVolterra simulator
def _simulator_unflat():
    import bayesflow as bf

    return bf.simulators.LotkaVolterra(flatten=False)


def generate_datasets(seed: int, n_train: int, n_val: int, n_test: int) -> dict[str, dict[str, np.ndarray]]:
    simulator = _simulator_unflat() 

    def _sample(n: int, sub_seed: int) -> dict[str, np.ndarray]:
        np.random.seed(sub_seed)
        batch = simulator.sample(n)
        parameters = np.asarray(batch["parameters"], dtype=np.float64)
        observables = np.asarray(batch["observables"], dtype=np.float64)
        return {
            "parameters": parameters,
            "observables": observables,
            "observables_flat": observables.reshape(n, -1),
            "expert_stats": compute_expert_stats(observables),
        } # returns a different observable for each arm 

    return {
        "train": _sample(n_train, seed),
        "val": _sample(n_val, seed + 1),
        "test": _sample(n_test, seed + 2),
    }


def save_datasets(datasets: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    meta = {"splits": {}}
    for split, data in datasets.items():
        for key, value in data.items():
            arrays[f"{split}/{key}"] = value
        meta["splits"][split] = {k: list(v.shape) for k, v in data.items()}
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load_datasets(path: Path) -> dict[str, dict[str, np.ndarray]]:
    loaded = np.load(path)
    splits = sorted({key.split("/", 1)[0] for key in loaded.files})
    datasets = {}
    for split in splits:
        datasets[split] = {
            key.split("/", 1)[1]: loaded[f"{split}/{key.split('/', 1)[1]}"]
            for key in loaded.files
            if key.startswith(f"{split}/")
        }
    return ensure_expert_stats(datasets)


def ensure_expert_stats(datasets: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    """Backfill or refresh expert_stats when missing or stale (wrong feature count)."""
    from expert_stats import expert_stat_dim

    expected_dim = expert_stat_dim()
    for split_data in datasets.values():
        expert = split_data.get("expert_stats")
        if expert is None or expert.shape[-1] != expected_dim:
            split_data["expert_stats"] = compute_expert_stats(split_data["observables"])
    return datasets


def observables_for_arm(data: dict[str, np.ndarray], arm: cfg.ArmConfig) -> np.ndarray:
    if arm.condition_mode == "expert":
        return data["expert_stats"]
    if arm.condition_mode == "summary":
        return data["observables"]
    return data["observables_flat"]


def dataset_path(seed: int) -> Path:
    return cfg.DATA_DIR / f"seed_{seed}.npz"
