"""Main experiment runner for matrix completion experiments."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .config import ExperimentConfig, ExperimentResult
from .datasets import load_dataset, DatasetInfo
from .metrics import compute_all_metrics
from .splits import create_splits, get_split_stats
from .utils import set_seed


class ExperimentRunner:
    """Main class for running matrix completion experiments.

    This class handles data loading, splitting, and evaluation in a reproducible
    way. Use it to ensure consistent experimental setup across different methods.

    Example:
        >>> config = ExperimentConfig(
        ...     dataset="spinning_top",
        ...     game_name="AlphaStar",
        ...     observation_rate=0.3,
        ...     seed=42
        ... )
        >>> runner = ExperimentRunner(config).setup()
        >>> observed, train_mask = runner.get_training_data()
        >>> # Train your model...
        >>> predictions = my_model.complete(observed, train_mask)
        >>> results = runner.evaluate(predictions)
        >>> print(results.summary())
    """

    def __init__(self, config: ExperimentConfig):
        """Initialize the experiment runner.

        Args:
            config: Experiment configuration
        """
        self.config = config
        self._dataset_info: DatasetInfo | None = None
        self._matrix: np.ndarray | None = None
        self._observation_mask: np.ndarray | None = None
        self._train_mask: np.ndarray | None = None
        self._val_mask: np.ndarray | None = None
        self._test_mask: np.ndarray | None = None
        self._is_setup = False

    def setup(self) -> ExperimentRunner:
        """Load data and create train/val/test splits.

        This method sets the random seed, loads the dataset, creates observation
        masks, and splits into train/val/test sets.

        Returns:
            self (for method chaining)
        """
        # Set seed for reproducibility
        set_seed(self.config.seed)

        # Load dataset
        self._dataset_info = load_dataset(
            self.config.dataset, game_name=self.config.game_name
        )
        self._matrix = self._dataset_info.matrix.copy()

        # Create observation mask and splits
        existing_mask = self._dataset_info.mask
        (
            self._observation_mask,
            self._train_mask,
            self._val_mask,
            self._test_mask,
        ) = create_splits(
            shape=self._matrix.shape,
            observation_rate=self.config.observation_rate,
            split_config=self.config.split,
            seed=self.config.seed,
            existing_mask=existing_mask,
        )

        self._is_setup = True
        return self

    def _check_setup(self) -> None:
        """Check that setup() has been called."""
        if not self._is_setup:
            raise RuntimeError("Must call setup() before using the runner")

    @property
    def matrix(self) -> np.ndarray:
        """Get the ground truth matrix."""
        self._check_setup()
        return self._matrix

    @property
    def shape(self) -> tuple[int, int]:
        """Get the matrix shape."""
        self._check_setup()
        return self._matrix.shape

    @property
    def train_mask(self) -> np.ndarray:
        """Get the training set mask."""
        self._check_setup()
        return self._train_mask

    @property
    def val_mask(self) -> np.ndarray:
        """Get the validation set mask."""
        self._check_setup()
        return self._val_mask

    @property
    def test_mask(self) -> np.ndarray:
        """Get the test set mask."""
        self._check_setup()
        return self._test_mask

    @property
    def observation_mask(self) -> np.ndarray:
        """Get the full observation mask (train + val + test)."""
        self._check_setup()
        return self._observation_mask

    def get_training_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Get training data for model fitting.

        Returns:
            Tuple of (observed_matrix, train_mask) where:
            - observed_matrix: Matrix with training values filled in, others zeroed
            - train_mask: Boolean mask indicating training entries
        """
        self._check_setup()

        # Create observed matrix with only training values
        observed = np.zeros_like(self._matrix)
        observed[self._train_mask] = self._matrix[self._train_mask]

        return observed, self._train_mask.copy()

    def get_observed_matrix(self) -> np.ndarray:
        """Get matrix with all observed entries (train + val + test).

        Useful for methods that use validation data during training.

        Returns:
            Matrix with observed values, unobserved entries are zero
        """
        self._check_setup()

        observed = np.zeros_like(self._matrix)
        observed[self._observation_mask] = self._matrix[self._observation_mask]
        return observed

    def evaluate(
        self,
        predictions: np.ndarray,
        store_predictions: bool = False,
    ) -> ExperimentResult:
        """Evaluate predictions against ground truth.

        Args:
            predictions: Completed matrix predictions
            store_predictions: Whether to store predictions in the result

        Returns:
            ExperimentResult with all metrics computed
        """
        self._check_setup()

        if predictions.shape != self._matrix.shape:
            raise ValueError(
                f"Predictions shape {predictions.shape} doesn't match "
                f"matrix shape {self._matrix.shape}"
            )

        value_range = self.config.value_range

        # Compute metrics on each split
        train_metrics = compute_all_metrics(
            predictions, self._matrix, self._train_mask, value_range
        )
        val_metrics = compute_all_metrics(
            predictions, self._matrix, self._val_mask, value_range
        )
        test_metrics = compute_all_metrics(
            predictions, self._matrix, self._test_mask, value_range
        )

        return ExperimentResult(
            train_rmse=train_metrics["rmse"],
            val_rmse=val_metrics["rmse"],
            test_rmse=test_metrics["rmse"],
            train_mae=train_metrics["mae"],
            val_mae=val_metrics["mae"],
            test_mae=test_metrics["mae"],
            val_ece=val_metrics["ece"],
            test_ece=test_metrics["ece"],
            val_brier=val_metrics["brier"],
            test_brier=test_metrics["brier"],
            config=self.config,
        )

    def get_split_stats(self) -> dict:
        """Get statistics about the current splits.

        Returns:
            Dictionary with split statistics
        """
        self._check_setup()
        return get_split_stats(self._train_mask, self._val_mask, self._test_mask)

    def print_setup_info(self) -> None:
        """Print information about the experiment setup."""
        self._check_setup()

        stats = self.get_split_stats()
        print("=" * 50)
        print("Experiment Setup")
        print("=" * 50)
        print(f"Dataset: {self.config.dataset}")
        if self.config.game_name:
            print(f"Game: {self.config.game_name}")
        print(f"Matrix shape: {stats['matrix_shape']}")
        print(f"Observation rate: {self.config.observation_rate:.1%}")
        print(f"Seed: {self.config.seed}")
        print("-" * 50)
        print("Split Statistics:")
        print(f"  Train: {stats['n_train']:,} ({stats['train_ratio']:.1%})")
        print(f"  Val:   {stats['n_val']:,} ({stats['val_ratio']:.1%})")
        print(f"  Test:  {stats['n_test']:,} ({stats['test_ratio']:.1%})")
        print(f"  Total: {stats['n_total']:,} observed entries")
        print("=" * 50)


def run_experiment(
    config: ExperimentConfig,
    completion_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    verbose: bool = True,
) -> ExperimentResult:
    """Convenience function to run a complete experiment.

    Args:
        config: Experiment configuration
        completion_fn: Function that takes (observed_matrix, mask) and returns
                      the completed matrix
        verbose: Whether to print setup info and results

    Returns:
        ExperimentResult with all metrics
    """
    runner = ExperimentRunner(config).setup()

    if verbose:
        runner.print_setup_info()

    observed, train_mask = runner.get_training_data()
    predictions = completion_fn(observed, train_mask)
    results = runner.evaluate(predictions)

    if verbose:
        print(results.summary())

    return results


def run_multiple_seeds(
    base_config: ExperimentConfig,
    completion_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    seeds: list[int],
    verbose: bool = True,
) -> list[ExperimentResult]:
    """Run experiment with multiple seeds and aggregate results.

    Args:
        base_config: Base experiment configuration (seed will be overwritten)
        completion_fn: Completion function
        seeds: List of seeds to use
        verbose: Whether to print progress

    Returns:
        List of ExperimentResult, one per seed
    """
    results = []

    for i, seed in enumerate(seeds):
        if verbose:
            print(f"\n{'='*50}")
            print(f"Running seed {seed} ({i+1}/{len(seeds)})")
            print("=" * 50)

        # Create config with new seed
        config = ExperimentConfig(
            dataset=base_config.dataset,
            game_name=base_config.game_name,
            observation_rate=base_config.observation_rate,
            split=base_config.split,
            seed=seed,
            value_range=base_config.value_range,
        )

        result = run_experiment(config, completion_fn, verbose=False)
        results.append(result)

        if verbose:
            print(f"Test RMSE: {result.test_rmse:.4f}")
            print(f"Test ECE:  {result.test_ece:.4f}")

    if verbose and len(results) > 1:
        test_rmses = [r.test_rmse for r in results]
        test_eces = [r.test_ece for r in results]
        print(f"\n{'='*50}")
        print("Aggregate Results")
        print("=" * 50)
        print(f"Test RMSE: {np.mean(test_rmses):.4f} +/- {np.std(test_rmses):.4f}")
        print(f"Test ECE:  {np.mean(test_eces):.4f} +/- {np.std(test_eces):.4f}")

    return results
