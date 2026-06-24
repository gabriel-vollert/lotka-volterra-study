"""Evaluate trained workflows on held-out test data."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import config as cfg
from data_utils import dataset_path, load_datasets, observables_for_arm
from workflow_utils import load_trained_workflow


def compute_sbc_ranks(posterior_samples: np.ndarray, true_params: np.ndarray) -> np.ndarray:
    """Return rank fractions in [0, 1] for each test case and parameter."""
    n_test, n_samples, n_params = posterior_samples.shape
    ranks = np.empty((n_test, n_params), dtype=np.float64)
    for i in range(n_test):
        for j in range(n_params):
            ranks[i, j] = np.mean(posterior_samples[i, :, j] <= true_params[i, j])
    return ranks


def _ks_vs_uniform(ranks: np.ndarray) -> float:
    from scipy.stats import kstest

    return float(kstest(ranks, "uniform").statistic)


def evaluate_arm(arm: cfg.ArmConfig, seed: int, n_samples: int | None = None) -> tuple[pd.DataFrame, dict]:
    datasets = load_datasets(dataset_path(seed))
    test = datasets["test"]
    n_test = int(test["parameters"].shape[0])

    t0 = time.perf_counter()
    workflow = load_trained_workflow(arm, seed)
    load_wall_s = time.perf_counter() - t0

    conditions = {"observables": observables_for_arm(test, arm)}
    n_draws = n_samples or cfg.N_POSTERIOR_SAMPLES

    t0 = time.perf_counter()
    samples = workflow.sample(conditions=conditions, num_samples=n_draws)
    sample_wall_s = time.perf_counter() - t0

    posterior = np.asarray(samples["parameters"], dtype=np.float64)

    t0 = time.perf_counter()
    sbc = compute_sbc_ranks(posterior, test["parameters"])
    cfg.ensure_dirs()
    np.savez(
        cfg.METRICS_DIR / f"sbc_ranks_{arm.name}_seed_{seed}.npz",
        ranks=sbc,
        parameter_names=np.array(cfg.PARAMETER_NAMES),
        arm=arm.name,
        seed=seed,
        n_posterior_samples=n_draws,
    )
    post_mean = posterior.mean(axis=1)
    rmse = np.sqrt(np.mean((post_mean - test["parameters"]) ** 2, axis=0))
    nrmse = rmse / np.std(test["parameters"], axis=0)

    default_metrics = workflow.compute_default_diagnostics(
        test_data=conditions | {"parameters": test["parameters"]},
        samples={"parameters": posterior},
        as_data_frame=True,
    )
    metrics_wall_s = time.perf_counter() - t0

    rows = []
    for j, name in enumerate(cfg.PARAMETER_NAMES):
        row = {
            "arm": arm.name,
            "label": arm.label,
            "seed": seed,
            "summary_dim": arm.summary_dim,
            "condition_dim": arm.condition_dim,
            "parameter": name,
            "rmse": float(rmse[j]),
            "nrmse": float(nrmse[j]),
            "sbc_mean_rank": float(sbc[:, j].mean()),
            "sbc_ks_uniform": float(_ks_vs_uniform(sbc[:, j])),
        }
        if isinstance(default_metrics, pd.DataFrame) and name in default_metrics.index:
            for col in default_metrics.columns:
                row[col] = float(default_metrics.loc[name, col])
        rows.append(row)

    summary = pd.DataFrame(rows)
    out_path = cfg.METRICS_DIR / f"{arm.name}_seed_{seed}.csv"
    summary.to_csv(out_path, index=False)

    runtime = {
        "arm": arm.name,
        "label": arm.label,
        "seed": seed,
        "condition_dim": arm.condition_dim,
        "n_test": n_test,
        "n_posterior_samples": n_draws,
        "load_wall_s": load_wall_s,
        "sample_wall_s": sample_wall_s,
        "metrics_wall_s": metrics_wall_s,
        "sample_per_obs_ms": 1000.0 * sample_wall_s / n_test,
        "sample_per_draw_ms": 1000.0 * sample_wall_s / (n_test * n_draws),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    runtime_path = cfg.METRICS_DIR / f"runtime_{arm.name}_seed_{seed}.json"
    runtime_path.write_text(json.dumps(runtime, indent=2))
    return summary, runtime


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained arms")
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help=f"Posterior draws per test case (default: config N_POSTERIOR_SAMPLES={cfg.N_POSTERIOR_SAMPLES})",
    )
    args = parser.parse_args()

    arms = [a for a in cfg.ARMS if args.arms is None or a.name in args.arms]
    seeds = args.seeds if args.seeds is not None else cfg.SEEDS

    all_frames = []
    runtime_rows = []
    for seed in seeds:
        for arm in arms:
            print(f"Evaluating arm={arm.name} seed={seed}")
            summary, runtime = evaluate_arm(arm, seed, n_samples=args.n_samples)
            all_frames.append(summary)
            runtime_rows.append(runtime)
            print(
                f"  sample_wall_s={runtime['sample_wall_s']:.1f}s "
                f"({runtime['sample_per_obs_ms']:.1f} ms/obs)"
            )

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(cfg.METRICS_DIR / "all_metrics.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(cfg.METRICS_DIR / "runtimes.csv", index=False)
    print(f"Wrote {cfg.METRICS_DIR / 'all_metrics.csv'}")
    print(f"Wrote {cfg.METRICS_DIR / 'runtimes.csv'}")


if __name__ == "__main__":
    main()
