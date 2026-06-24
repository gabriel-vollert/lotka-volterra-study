"""Aggregate metrics and generate thesis figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kstest

import config as cfg


def load_all_metrics() -> pd.DataFrame:
    path = cfg.METRICS_DIR / "all_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run evaluate.py first. Missing {path}")
    return pd.read_csv(path)


def load_train_runtimes() -> pd.DataFrame:
    rows = []
    for arm in cfg.ARMS:
        for seed in cfg.SEEDS:
            meta_path = cfg.arm_output_dir(arm, seed) / "run_meta.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text())
            rows.append(
                {
                    "arm": meta["arm"],
                    "label": meta.get("label", arm.label),
                    "seed": meta["seed"],
                    "train_wall_s": meta.get("train_wall_s"),
                    "seconds_per_epoch": meta.get("seconds_per_epoch"),
                    "epochs": meta.get("epochs"),
                    "device": meta.get("device"),
                }
            )
    return pd.DataFrame(rows)


def load_eval_runtimes() -> pd.DataFrame:
    path = cfg.METRICS_DIR / "runtimes.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run evaluate.py first. Missing {path}")
    return pd.read_csv(path)


def build_runtime_quality(metrics: pd.DataFrame, train_rt: pd.DataFrame, eval_rt: pd.DataFrame) -> pd.DataFrame:
    quality = (
        metrics.groupby(["arm", "label"], as_index=False)
        .agg(
            mean_nrmse=("nrmse", "mean"),
            mean_sbc_ks=("sbc_ks_uniform", "mean"),
            mean_rmse=("rmse", "mean"),
        )
    )
    train_agg = train_rt.groupby(["arm", "label"], as_index=False).agg(
        train_wall_s_mean=("train_wall_s", "mean"),
        seconds_per_epoch_mean=("seconds_per_epoch", "mean"),
    )
    eval_agg = eval_rt.groupby(["arm", "label"], as_index=False).agg(
        sample_wall_s_mean=("sample_wall_s", "mean"),
        sample_per_obs_ms_mean=("sample_per_obs_ms", "mean"),
        sample_per_draw_ms_mean=("sample_per_draw_ms", "mean"),
        load_wall_s_mean=("load_wall_s", "mean"),
    )
    merged = quality.merge(train_agg, on=["arm", "label"], how="left")
    merged = merged.merge(eval_agg, on=["arm", "label"], how="left")
    return merged


def _arm_order(df: pd.DataFrame) -> pd.DataFrame:
    order = [a.name for a in cfg.ARMS]
    out = df.copy()
    out["arm"] = pd.Categorical(out["arm"], categories=order, ordered=True)
    return out.sort_values("arm")


def plot_metric_by_arm(df: pd.DataFrame, metric: str, out: Path) -> None:
    agg = _arm_order(df.groupby(["arm", "label"], as_index=False)[metric].mean())

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=agg, x="label", y=metric, ax=ax, color="#4C72B0")
    ax.set_xlabel("Summary network configuration")
    ax.set_ylabel(metric)
    ax.set_title(f"Lotka-Volterra: {metric} by arm")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_sbc_histograms(df: pd.DataFrame, out_dir: Path) -> None:
    agg = df.groupby(["arm", "label", "parameter"], as_index=False)["sbc_mean_rank"].mean()
    agg["calibration_bias"] = (agg["sbc_mean_rank"] - 0.5).abs()
    agg = _arm_order(agg)

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=agg, x="label", y="calibration_bias", hue="parameter", ax=ax)
    ax.set_xlabel("Summary network configuration")
    ax.set_ylabel("|mean SBC rank - 0.5|")
    ax.set_title("SBC calibration bias (lower is better)")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / "sbc_calibration_bias.png", dpi=150)
    plt.close(fig)


def load_sbc_ranks() -> dict[str, np.ndarray]:
    """Load SBC rank arrays pooled across seeds, keyed by arm name."""
    pooled: dict[str, list[np.ndarray]] = {arm.name: [] for arm in cfg.ARMS}
    for path in sorted(cfg.METRICS_DIR.glob("sbc_ranks_*_seed_*.npz")):
        data = np.load(path, allow_pickle=True)
        arm = str(data["arm"])
        if arm in pooled:
            pooled[arm].append(np.asarray(data["ranks"], dtype=np.float64))
    return {arm: np.concatenate(chunks, axis=0) for arm, chunks in pooled.items() if chunks}


def _ks_vs_uniform(ranks: np.ndarray) -> float:
    return float(kstest(ranks, "uniform").statistic)


def plot_sbc_rank_distributions_by_arm(out_dir: Path) -> None:
    pooled = load_sbc_ranks()
    if not pooled:
        print("Skipping SBC rank histograms: no sbc_ranks_*_seed_*.npz in metrics dir")
        return

    n_bins = 20
    param_names = cfg.PARAMETER_NAMES

    for arm_cfg in cfg.ARMS:
        ranks = pooled.get(arm_cfg.name)
        if ranks is None:
            continue

        fig, axes = plt.subplots(2, 2, figsize=(9, 7))
        fig.suptitle(f"SBC rank distributions — {arm_cfg.label}", fontsize=13)

        for j, (ax, pname) in enumerate(zip(axes.flat, param_names)):
            col = ranks[:, j]
            n_ranks = len(col)
            expected = n_ranks / n_bins
            sns.histplot(col, bins=n_bins, binrange=(0.0, 1.0), ax=ax, color="#4C72B0", alpha=0.85, edgecolor="white")
            ax.axhline(expected, color="gray", linestyle="--", linewidth=1.2, label="Uniform expectation")
            ks = _ks_vs_uniform(col)
            ax.set_title(f"{pname} (KS={ks:.3f})")
            ax.set_xlabel("SBC rank (fractional)")
            ax.set_ylabel("Count")
            ax.set_xlim(0.0, 1.0)
            if j == 0:
                ax.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(out_dir / f"sbc_ranks_{arm_cfg.name}.png", dpi=150)
        plt.close(fig)


def load_training_histories() -> dict[str, dict[int, dict[str, list[float]]]]:
    """Return {arm: {seed: history_dict}} from history.json files."""
    histories: dict[str, dict[int, dict[str, list[float]]]] = {}
    for arm in cfg.ARMS:
        for seed in cfg.SEEDS:
            path = cfg.arm_output_dir(arm, seed) / "history.json"
            if not path.exists():
                continue
            history = json.loads(path.read_text())
            histories.setdefault(arm.name, {})[seed] = history
    return histories


def plot_loss_by_arm(out_dir: Path) -> None:
    histories = load_training_histories()
    if not histories:
        print("Skipping loss plots: no history.json files under results/models")
        return

    seed_colors = ["#4C72B0", "#55A868", "#C44E52"]

    for arm_cfg in cfg.ARMS:
        arm_hist = histories.get(arm_cfg.name)
        if not arm_hist:
            continue

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, (seed, history) in enumerate(sorted(arm_hist.items())):
            color = seed_colors[i % len(seed_colors)]
            train_loss = history.get("loss", [])
            epochs = np.arange(1, len(train_loss) + 1)
            ax.plot(epochs, train_loss, color=color, linewidth=1.5, label=f"train seed {seed}")
            val_loss = history.get("val_loss")
            if val_loss:
                val_epochs = np.arange(1, len(val_loss) + 1)
                ax.plot(
                    val_epochs,
                    val_loss,
                    color=color,
                    linewidth=1.5,
                    linestyle="--",
                    marker="o",
                    markersize=3,
                    alpha=0.85,
                    label=f"val seed {seed}",
                )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("NLL (−log density)")
        ax.set_title(f"Training loss — {arm_cfg.label} (lower is better)")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        fig.savefig(out_dir / f"loss_{arm_cfg.name}.png", dpi=150)
        plt.close(fig)


def plot_train_time_by_arm(train_rt: pd.DataFrame, out: Path) -> None:
    agg = _arm_order(train_rt.groupby(["arm", "label"], as_index=False)["train_wall_s"].mean())

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=agg, x="label", y="train_wall_s", ax=ax, color="#55A868")
    ax.set_xlabel("Configuration")
    ax.set_ylabel("Training wall time (s)")
    ax.set_title("One-time training cost by arm")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_inference_time_by_arm(eval_rt: pd.DataFrame, out: Path) -> None:
    agg = _arm_order(eval_rt.groupby(["arm", "label"], as_index=False)["sample_per_obs_ms"].mean())

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=agg, x="label", y="sample_per_obs_ms", ax=ax, color="#C44E52")
    ax.set_xlabel("Configuration")
    ax.set_ylabel("Posterior sampling (ms / test observation)")
    ax.set_title("Amortized inference cost by arm")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_runtime_vs_quality(rq: pd.DataFrame, x_col: str, y_col: str, xlabel: str, ylabel: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for _, row in rq.iterrows():
        ax.scatter(row[x_col], row[y_col], s=80)
        ax.annotate(row["arm"], (row[x_col], row[y_col]), textcoords="offset points", xytext=(4, 4), fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs {xlabel}")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot aggregated evaluation metrics and runtimes")
    parser.parse_args()
    cfg.ensure_dirs()

    df = load_all_metrics()
    for metric in ["nrmse", "rmse", "sbc_ks_uniform"]:
        if metric in df.columns:
            plot_metric_by_arm(df, metric, cfg.FIGURES_DIR / f"{metric}_by_arm.png")
    plot_sbc_histograms(df, cfg.FIGURES_DIR)
    plot_sbc_rank_distributions_by_arm(cfg.FIGURES_DIR)
    plot_loss_by_arm(cfg.FIGURES_DIR)

    train_rt = load_train_runtimes()
    if not train_rt.empty:
        plot_train_time_by_arm(train_rt, cfg.FIGURES_DIR / "train_time_by_arm.png")

    try:
        eval_rt = load_eval_runtimes()
        plot_inference_time_by_arm(eval_rt, cfg.FIGURES_DIR / "inference_time_by_arm.png")

        if not train_rt.empty:
            rq = build_runtime_quality(df, train_rt, eval_rt)
            rq.to_csv(cfg.METRICS_DIR / "runtime_quality.csv", index=False)
            plot_runtime_vs_quality(
                rq,
                "sample_per_obs_ms_mean",
                "mean_nrmse",
                "Inference time (ms / obs)",
                "Mean NRMSE",
                cfg.FIGURES_DIR / "runtime_vs_nrmse.png",
            )
            plot_runtime_vs_quality(
                rq,
                "sample_per_obs_ms_mean",
                "mean_sbc_ks",
                "Inference time (ms / obs)",
                "Mean SBC KS statistic",
                cfg.FIGURES_DIR / "runtime_vs_sbc_ks.png",
            )
            plot_runtime_vs_quality(
                rq,
                "train_wall_s_mean",
                "mean_nrmse",
                "Training time (s)",
                "Mean NRMSE",
                cfg.FIGURES_DIR / "train_time_vs_nrmse.png",
            )
    except FileNotFoundError as exc:
        print(f"Skipping runtime plots: {exc}")

    print(f"Figures saved to {cfg.FIGURES_DIR}")


if __name__ == "__main__":
    main()
