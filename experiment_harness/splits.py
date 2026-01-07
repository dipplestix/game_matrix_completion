"""Train/val/test splitting utilities for matrix completion."""

import numpy as np

from .config import SplitConfig


def create_observation_mask(
    shape: tuple[int, int],
    observation_rate: float,
    seed: int,
    existing_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Create a random observation mask for a matrix.

    Args:
        shape: Shape of the matrix (n_rows, n_cols)
        observation_rate: Fraction of entries to observe (0, 1]
        seed: Random seed for reproducibility
        existing_mask: If provided, sample only from entries that are True in this mask

    Returns:
        Boolean mask where True indicates an observed entry
    """
    rng = np.random.RandomState(seed)

    if existing_mask is not None:
        # Sample from pre-existing observations (e.g., for MovieLens)
        observed_indices = np.where(existing_mask.ravel())[0]
        n_to_sample = int(observation_rate * len(observed_indices))
        n_to_sample = max(1, min(n_to_sample, len(observed_indices)))

        sampled_indices = rng.choice(
            observed_indices, size=n_to_sample, replace=False
        )

        mask = np.zeros(shape, dtype=bool)
        mask.ravel()[sampled_indices] = True
    else:
        # Sample uniformly from all entries
        n_total = shape[0] * shape[1]
        n_to_observe = int(observation_rate * n_total)
        n_to_observe = max(1, min(n_to_observe, n_total))

        flat_indices = rng.choice(n_total, size=n_to_observe, replace=False)
        mask = np.zeros(n_total, dtype=bool)
        mask[flat_indices] = True
        mask = mask.reshape(shape)

    return mask


def split_observations(
    observation_mask: np.ndarray,
    split_config: SplitConfig,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split observed entries into train/val/test sets.

    Args:
        observation_mask: Boolean mask of observed entries
        split_config: Configuration specifying split ratios
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_mask, val_mask, test_mask) boolean arrays
    """
    rng = np.random.RandomState(seed)

    # Get indices of observed entries
    observed_indices = np.where(observation_mask.ravel())[0]
    n_observed = len(observed_indices)

    # Shuffle indices
    shuffled = rng.permutation(observed_indices)

    # Compute split points
    n_train = int(split_config.train_ratio * n_observed)
    n_val = int(split_config.val_ratio * n_observed)
    # Test gets the remainder to ensure all observations are used
    n_test = n_observed - n_train - n_val

    # Ensure at least 1 sample in each split if possible
    if n_observed >= 3:
        n_train = max(1, n_train)
        n_val = max(1, n_val)
        n_test = max(1, n_test)
        # Rebalance if needed
        total = n_train + n_val + n_test
        if total > n_observed:
            excess = total - n_observed
            n_train = max(1, n_train - excess)

    # Split indices
    train_indices = shuffled[:n_train]
    val_indices = shuffled[n_train : n_train + n_val]
    test_indices = shuffled[n_train + n_val :]

    # Create masks
    shape = observation_mask.shape
    flat_shape = observation_mask.size

    train_mask = np.zeros(flat_shape, dtype=bool)
    val_mask = np.zeros(flat_shape, dtype=bool)
    test_mask = np.zeros(flat_shape, dtype=bool)

    train_mask[train_indices] = True
    val_mask[val_indices] = True
    test_mask[test_indices] = True

    train_mask = train_mask.reshape(shape)
    val_mask = val_mask.reshape(shape)
    test_mask = test_mask.reshape(shape)

    return train_mask, val_mask, test_mask


def create_splits(
    shape: tuple[int, int],
    observation_rate: float,
    split_config: SplitConfig,
    seed: int,
    existing_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create observation mask and split into train/val/test in one step.

    This is a convenience function combining create_observation_mask and
    split_observations.

    Args:
        shape: Shape of the matrix (n_rows, n_cols)
        observation_rate: Fraction of entries to observe
        split_config: Configuration for train/val/test ratios
        seed: Random seed for reproducibility
        existing_mask: If provided, sample only from these entries

    Returns:
        Tuple of (observation_mask, train_mask, val_mask, test_mask)
    """
    # Use different seeds for observation and splitting to ensure independence
    obs_mask = create_observation_mask(
        shape, observation_rate, seed=seed, existing_mask=existing_mask
    )

    train_mask, val_mask, test_mask = split_observations(
        obs_mask, split_config, seed=seed + 1000
    )

    return obs_mask, train_mask, val_mask, test_mask


def get_split_stats(
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
) -> dict:
    """Get statistics about the train/val/test split.

    Args:
        train_mask: Boolean mask for training set
        val_mask: Boolean mask for validation set
        test_mask: Boolean mask for test set

    Returns:
        Dictionary with split statistics
    """
    n_train = train_mask.sum()
    n_val = val_mask.sum()
    n_test = test_mask.sum()
    n_total = n_train + n_val + n_test

    return {
        "n_train": int(n_train),
        "n_val": int(n_val),
        "n_test": int(n_test),
        "n_total": int(n_total),
        "train_ratio": n_train / n_total if n_total > 0 else 0,
        "val_ratio": n_val / n_total if n_total > 0 else 0,
        "test_ratio": n_test / n_total if n_total > 0 else 0,
        "matrix_shape": train_mask.shape,
        "matrix_size": train_mask.size,
        "observation_rate": n_total / train_mask.size if train_mask.size > 0 else 0,
    }
