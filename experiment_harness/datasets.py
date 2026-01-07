"""Dataset loaders for matrix completion experiments."""

import pickle
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .utils import get_data_dir


class DatasetInfo(NamedTuple):
    """Information about a loaded dataset."""

    matrix: np.ndarray
    name: str
    value_range: tuple[float, float]
    mask: np.ndarray | None  # Pre-existing observation mask (for datasets with missing values)
    metadata: dict


def load_spinning_top(game_name: str | None = None) -> dict[str, DatasetInfo]:
    """Load spinning top payoff matrices.

    Args:
        game_name: If provided, load only this game. Otherwise load all games.

    Returns:
        Dictionary mapping game name to DatasetInfo
    """
    data_dir = get_data_dir()
    pkl_path = data_dir / "spinning_top_payoffs.pkl"

    if not pkl_path.exists():
        raise FileNotFoundError(f"Spinning top data not found at {pkl_path}")

    with open(pkl_path, "rb") as f:
        payoffs = pickle.load(f)

    results = {}

    if game_name is not None:
        if game_name not in payoffs:
            available = list(payoffs.keys())
            raise ValueError(
                f"Game '{game_name}' not found. Available games:\n{available}"
            )
        matrix = payoffs[game_name]
        results[game_name] = DatasetInfo(
            matrix=matrix.astype(np.float64),
            name=game_name,
            value_range=(-1.0, 1.0),
            mask=None,  # Fully observed
            metadata={
                "type": "payoff_matrix",
                "n_strategies": matrix.shape[0],
                "is_symmetric": False,
                "is_antisymmetric": np.allclose(matrix + matrix.T, 0),
            },
        )
    else:
        for name, matrix in payoffs.items():
            results[name] = DatasetInfo(
                matrix=matrix.astype(np.float64),
                name=name,
                value_range=(-1.0, 1.0),
                mask=None,
                metadata={
                    "type": "payoff_matrix",
                    "n_strategies": matrix.shape[0],
                    "is_symmetric": False,
                    "is_antisymmetric": np.allclose(matrix + matrix.T, 0),
                },
            )

    return results


def load_jester(version: int = 1) -> DatasetInfo:
    """Load Jester joke ratings dataset.

    The Jester dataset contains continuous ratings in [-10, 10].
    Value 99 indicates missing/unrated jokes.

    Args:
        version: Dataset version (1, 2, or 3). Use -1 for combined.

    Returns:
        DatasetInfo with the ratings matrix
    """
    data_dir = get_data_dir()

    if version == -1:
        npy_path = data_dir / "jester-combined.npy"
    else:
        npy_path = data_dir / f"jester-{version}.npy"

    if not npy_path.exists():
        raise FileNotFoundError(f"Jester data not found at {npy_path}")

    matrix = np.load(npy_path)

    # Jester uses 99 to indicate missing values
    mask = matrix != 99
    matrix = matrix.astype(np.float64)
    matrix[~mask] = 0  # Zero out missing values

    return DatasetInfo(
        matrix=matrix,
        name=f"jester-{version}" if version != -1 else "jester-combined",
        value_range=(-10.0, 10.0),
        mask=mask,
        metadata={
            "type": "ratings",
            "n_users": matrix.shape[0],
            "n_items": matrix.shape[1],
            "n_observed": mask.sum(),
            "density": mask.sum() / mask.size,
        },
    )


def load_movielens(variant: str = "100k") -> DatasetInfo:
    """Load MovieLens ratings dataset.

    Args:
        variant: Dataset variant ("100k" or "1m")

    Returns:
        DatasetInfo with the ratings matrix
    """
    data_dir = get_data_dir()

    if variant == "100k":
        data_path = data_dir / "ml-100k" / "u.data"
        n_users, n_items = 943, 1682  # Known dimensions for 100k
    elif variant == "1m":
        data_path = data_dir / "ml-1m" / "ratings.dat"
        n_users, n_items = 6040, 3952  # Known dimensions for 1m
    else:
        raise ValueError(f"Unknown MovieLens variant: {variant}. Use '100k' or '1m'.")

    if not data_path.exists():
        raise FileNotFoundError(f"MovieLens data not found at {data_path}")

    # Initialize matrix with zeros (missing values)
    matrix = np.zeros((n_users, n_items), dtype=np.float64)
    mask = np.zeros((n_users, n_items), dtype=bool)

    # Read ratings
    if variant == "100k":
        # Format: user_id \t item_id \t rating \t timestamp
        with open(data_path, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                user_id = int(parts[0]) - 1  # 1-indexed to 0-indexed
                item_id = int(parts[1]) - 1
                rating = float(parts[2])
                matrix[user_id, item_id] = rating
                mask[user_id, item_id] = True
    elif variant == "1m":
        # Format: user_id::item_id::rating::timestamp
        with open(data_path, "r") as f:
            for line in f:
                parts = line.strip().split("::")
                user_id = int(parts[0]) - 1
                item_id = int(parts[1]) - 1
                rating = float(parts[2])
                if user_id < n_users and item_id < n_items:
                    matrix[user_id, item_id] = rating
                    mask[user_id, item_id] = True

    return DatasetInfo(
        matrix=matrix,
        name=f"movielens-{variant}",
        value_range=(1.0, 5.0),
        mask=mask,
        metadata={
            "type": "ratings",
            "n_users": n_users,
            "n_items": n_items,
            "n_observed": mask.sum(),
            "density": mask.sum() / mask.size,
        },
    )


def load_dataset(
    dataset: str, game_name: str | None = None, **kwargs
) -> DatasetInfo:
    """Load a dataset by name.

    Args:
        dataset: Dataset name ("spinning_top", "jester", "movielens")
        game_name: For spinning_top, the specific game to load
        **kwargs: Additional arguments passed to the loader

    Returns:
        DatasetInfo for the requested dataset
    """
    if dataset == "spinning_top":
        results = load_spinning_top(game_name)
        if game_name is not None:
            return results[game_name]
        # Return first game if no specific game requested
        first_game = list(results.keys())[0]
        return results[first_game]
    elif dataset == "jester":
        version = kwargs.get("version", 1)
        return load_jester(version=version)
    elif dataset == "movielens":
        variant = kwargs.get("variant", "100k")
        return load_movielens(variant=variant)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def list_spinning_top_games() -> list[str]:
    """List all available games in the spinning top dataset."""
    data_dir = get_data_dir()
    pkl_path = data_dir / "spinning_top_payoffs.pkl"

    if not pkl_path.exists():
        raise FileNotFoundError(f"Spinning top data not found at {pkl_path}")

    with open(pkl_path, "rb") as f:
        payoffs = pickle.load(f)

    return sorted(payoffs.keys())
