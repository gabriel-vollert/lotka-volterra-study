"""Train all experimental arms"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import config as cfg
from data_utils import dataset_path, generate_datasets, load_datasets, save_datasets
from workflow_utils import build_workflow, split_for_training


def _device_info() -> str:
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            return str(gpus[0].name)
        return "CPU"
    except Exception:
        return "unknown"


def train_arm(
    arm: cfg.ArmConfig,
    seed: int,
    pilot: bool = False,
    epochs_override: int | None = None,
) -> Path:
    cfg.ensure_dirs()
    data_file = dataset_path(seed)
    if not data_file.exists():
        n_train = 256 if pilot else cfg.N_TRAIN
        n_val = 64 if pilot else cfg.N_VAL
        n_test = 64 if pilot else cfg.N_TEST
        save_datasets(generate_datasets(seed, n_train, n_val, n_test), data_file)

    datasets = load_datasets(data_file)
    out_dir = cfg.arm_output_dir(arm, seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    workflow = build_workflow(arm, checkpoint_dir=str(out_dir / "checkpoints"))
    train_data = split_for_training(datasets["train"], arm)
    val_data = split_for_training(datasets["val"], arm)

    if epochs_override is not None:
        epochs = epochs_override
    else:
        epochs = 2 if pilot else cfg.EPOCHS
    batch_size = 32 if pilot else cfg.BATCH_SIZE

    t0 = time.perf_counter()
    history = workflow.fit_offline(
        data=train_data,
        validation_data=val_data,
        epochs=epochs,
        batch_size=batch_size,
    )
    train_wall_s = time.perf_counter() - t0

    history_path = out_dir / "history.json"
    history_path.write_text(json.dumps({k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=2))

    meta = {
        "arm": arm.name,
        "label": arm.label,
        "seed": seed,
        "condition_mode": arm.condition_mode,
        "summary_dim": arm.summary_dim,
        "condition_dim": arm.condition_dim,
        "epochs": epochs,
        "batch_size": batch_size,
        "n_train": int(train_data["parameters"].shape[0]),
        "train_wall_s": train_wall_s,
        "seconds_per_epoch": train_wall_s / epochs if epochs else None,
        "device": _device_info(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  train_wall_s={train_wall_s:.1f}s ({train_wall_s / epochs:.1f}s/epoch)")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Lotka-Volterra summary-network arms")
    parser.add_argument("--pilot", action="store_true", help="Quick sanity run (256 sims, 2 epochs)")
    parser.add_argument("--arms", nargs="*", default=None, help="Arm names to train (default: all)")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Seeds to use (default: config.SEEDS)")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override epoch count (uses full N_TRAIN unless --pilot)",
    )
    args = parser.parse_args()

    arms = [a for a in cfg.ARMS if args.arms is None or a.name in args.arms]
    seeds = args.seeds if args.seeds is not None else cfg.SEEDS

    for seed in seeds:
        for arm in arms:
            print(f"\n=== Training arm={arm.name} seed={seed} pilot={args.pilot} ===")
            out = train_arm(arm, seed, pilot=args.pilot, epochs_override=args.epochs)
            print(f"Saved to {out}")


if __name__ == "__main__":
    main()
