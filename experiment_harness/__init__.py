"""Experiment harness for matrix completion research.

This package provides a reusable framework for running matrix completion
experiments with consistent data loading, splitting, and evaluation.

Example:
    >>> from experiment_harness import ExperimentConfig, ExperimentRunner
    >>>
    >>> config = ExperimentConfig(
    ...     dataset="spinning_top",
    ...     game_name="AlphaStar",
    ...     observation_rate=0.3,
    ...     seed=42
    ... )
    >>>
    >>> runner = ExperimentRunner(config).setup()
    >>> observed, train_mask = runner.get_training_data()
    >>>
    >>> # Train your model and get predictions...
    >>> predictions = my_model.complete(observed, train_mask)
    >>>
    >>> results = runner.evaluate(predictions)
    >>> print(results.summary())
"""

from .config import ExperimentConfig, ExperimentResult, SplitConfig
from .datasets import (
    DatasetInfo,
    list_spinning_top_games,
    load_dataset,
    load_jester,
    load_movielens,
    load_spinning_top,
)
from .experiment import ExperimentRunner, run_experiment, run_multiple_seeds
from .metrics import (
    brier_score,
    compute_all_metrics,
    expected_calibration_error,
    mae,
    reliability_diagram_data,
    rmse,
)
from .splits import (
    create_observation_mask,
    create_splits,
    get_split_stats,
    split_observations,
)
from .utils import get_data_dir, load_config, save_config, set_seed

__all__ = [
    # Config
    "ExperimentConfig",
    "ExperimentResult",
    "SplitConfig",
    # Experiment runner
    "ExperimentRunner",
    "run_experiment",
    "run_multiple_seeds",
    # Datasets
    "DatasetInfo",
    "load_dataset",
    "load_spinning_top",
    "load_jester",
    "load_movielens",
    "list_spinning_top_games",
    # Splits
    "create_observation_mask",
    "create_splits",
    "split_observations",
    "get_split_stats",
    # Metrics
    "rmse",
    "mae",
    "expected_calibration_error",
    "brier_score",
    "compute_all_metrics",
    "reliability_diagram_data",
    # Utils
    "set_seed",
    "save_config",
    "load_config",
    "get_data_dir",
]

__version__ = "0.1.0"
