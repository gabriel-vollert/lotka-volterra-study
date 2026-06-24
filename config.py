"""Shared configuration for the Lotka-Volterra summary-network size study."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

NUM_PARAMS = 4 # number of parameters to infer
OBS_TIME_POINTS = 10 # number of time points in the observation (they get randomly sampled from the full trajectory)
OBS_SPECIES = 2 # number of species in the observation (prey and predator)
OBS_FLAT_DIM = OBS_TIME_POINTS * OBS_SPECIES

N_TRAIN = 10_000
N_VAL = 500 # deliberately small since there is no hyperparameter tuning yet
N_TEST = 300
EPOCHS = 150
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
FLOW_DEPTH = 6 # number of coupling layers stacked on top of each other in the inference network

SEEDS = [0, 1, 2]

SUMMARY_EMBED_DIMS = (64, 64, 64) 
SUMMARY_NUM_HEADS = (4, 4, 4)
# SUMMARY_MLP_DEPTHS = (2, 2, 2)
# SUMMARY_MLP_WIDTHS = (128, 128, 128)
SUMMARY_TIME_EMBED_DIM = 8 # number of embedding dimensions for the time points

# Expert statistics configuration:
EXPERT_ACF_LAGS = (1,)  # ACF lags per species (2 stats total: prey + predator at lag 1)
EXPERT_CCF_LAGS = (0, 1) # lagged cross-correlation for the prey and predator series. I use contemporaneous cross-correlation for now plus 1 lag. This yields 2 parameters.
EXPERT_EPS = 1e-8 # small epsilon to avoid log(0), does not affect number of parameters.
# In total this yields 8 expert statistics parameters: 2 mean, 2 log-variance, 2 ACF, 2 CCF.

N_POSTERIOR_SAMPLES = 1000 # number of samples to draw from the posterior for each parameter

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = RESULTS_DIR / "data"
MODELS_DIR = RESULTS_DIR / "models"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

ConditionMode = Literal["raw", "summary", "expert"]


def _expert_condition_dim() -> int:
    from expert_stats import expert_stat_dim

    return expert_stat_dim(EXPERT_ACF_LAGS, EXPERT_CCF_LAGS)


@dataclass(frozen=True)
class ArmConfig:
    name: str
    label: str
    condition_mode: ConditionMode
    summary_dim: int | None = None
    fraction: float | None = None

    @property
    def condition_dim(self) -> int:
        if self.condition_mode == "summary":
            assert self.summary_dim is not None
            return self.summary_dim
        if self.condition_mode == "expert":
            return _expert_condition_dim()
        return OBS_FLAT_DIM


# List of experimental arms:
ARMS: list[ArmConfig] = [
    ArmConfig("none", "No summary net", condition_mode="raw"),
    ArmConfig("half", "1/2 x d_theta", condition_mode="summary", summary_dim=2, fraction=0.5),
    ArmConfig("1x", "1 x d_theta", condition_mode="summary", summary_dim=4, fraction=1.0),
    ArmConfig("2x", "2 x d_theta", condition_mode="summary", summary_dim=8, fraction=2.0),
    ArmConfig("5x", "5 x d_theta", condition_mode="summary", summary_dim=20, fraction=5.0),
    ArmConfig("expert", "Hand-crafted stats", condition_mode="expert"),
]

PARAMETER_NAMES = [f"theta_{i}" for i in range(NUM_PARAMS)]


def arm_output_dir(arm: ArmConfig, seed: int) -> Path:
    return MODELS_DIR / arm.name / f"seed_{seed}"


def ensure_dirs() -> None:
    for path in (DATA_DIR, MODELS_DIR, METRICS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
