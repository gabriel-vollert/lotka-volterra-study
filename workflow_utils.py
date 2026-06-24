"""Build BayesFlow workflows for each experimental arm."""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import bayesflow as bf

import config as cfg


def _summary_network(summary_dim: int) -> bf.networks.TimeSeriesTransformer:
    return bf.networks.TimeSeriesTransformer(
        summary_dim=summary_dim,
        embed_dims=cfg.SUMMARY_EMBED_DIMS,
        num_heads=cfg.SUMMARY_NUM_HEADS,
        time_embed_dim=cfg.SUMMARY_TIME_EMBED_DIM,
    )


def build_workflow(arm: cfg.ArmConfig, checkpoint_dir: str | None = None) -> bf.BasicWorkflow:
    if arm.condition_mode == "summary":
        simulator = bf.simulators.LotkaVolterra(flatten=False)
        workflow = bf.BasicWorkflow(
            simulator=simulator,
            inference_network=bf.networks.CouplingFlow(depth=cfg.FLOW_DEPTH),
            summary_network=_summary_network(arm.summary_dim),
            inference_variables="parameters",
            summary_variables="observables",
            initial_learning_rate=cfg.LEARNING_RATE,
            standardize="all",
            checkpoint_filepath=checkpoint_dir,
            checkpoint_name="best",
            save_best_only=True,
        )
    else:
        simulator = bf.simulators.LotkaVolterra(flatten=True)
        workflow = bf.BasicWorkflow(
            simulator=simulator,
            inference_network=bf.networks.CouplingFlow(depth=cfg.FLOW_DEPTH),
            inference_variables="parameters",
            inference_conditions="observables",
            initial_learning_rate=cfg.LEARNING_RATE,
            standardize="all",
            checkpoint_filepath=checkpoint_dir,
            checkpoint_name="best",
            save_best_only=True,
        )
    return workflow


def split_for_training(data: dict[str, np.ndarray], arm: cfg.ArmConfig) -> dict[str, np.ndarray]:
    from data_utils import observables_for_arm

    return {
        "parameters": data["parameters"],
        "observables": observables_for_arm(data, arm),
    }


def load_trained_workflow(arm: cfg.ArmConfig, seed: int) -> bf.BasicWorkflow:
    import keras

    out_dir = cfg.arm_output_dir(arm, seed)
    checkpoint = out_dir / "checkpoints" / "best.keras"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing trained checkpoint: {checkpoint}")

    workflow = build_workflow(arm, checkpoint_dir=None)
    workflow.approximator = keras.saving.load_model(str(checkpoint))
    return workflow
