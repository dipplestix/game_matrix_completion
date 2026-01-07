"""Utility functions for experiment harness."""

import random
from pathlib import Path

import numpy as np

from .config import ExperimentConfig


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across numpy, random, and torch.

    Args:
        seed: The random seed to use
    """
    random.seed(seed)
    np.random.seed(seed)

    # Try to set torch seed if available
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # torch not installed


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    """Save experiment config to a JSON file.

    Args:
        config: The experiment configuration to save
        path: Path to save the config file
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config.to_json())


def load_config(path: str | Path) -> ExperimentConfig:
    """Load experiment config from a JSON file.

    Args:
        path: Path to the config file

    Returns:
        The loaded experiment configuration
    """
    path = Path(path)
    return ExperimentConfig.from_json(path.read_text())


def get_data_dir() -> Path:
    """Get the path to the data directory.

    Returns:
        Path to the data directory
    """
    # Look for data directory relative to this file
    module_dir = Path(__file__).parent
    data_dir = module_dir.parent / "data"
    if data_dir.exists():
        return data_dir

    # Fallback to current working directory
    cwd_data = Path.cwd() / "data"
    if cwd_data.exists():
        return cwd_data

    raise FileNotFoundError(
        f"Could not find data directory. Looked in:\n"
        f"  - {module_dir.parent / 'data'}\n"
        f"  - {Path.cwd() / 'data'}"
    )
