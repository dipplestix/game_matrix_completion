"""Configuration dataclasses for experiment harness."""

from dataclasses import dataclass, field, asdict
from typing import Any
import json


@dataclass
class SplitConfig:
    """Configuration for train/val/test splitting of observed entries."""

    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    def __post_init__(self):
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f} "
                f"(train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio})"
            )


@dataclass
class ExperimentConfig:
    """Main configuration for a matrix completion experiment.

    Attributes:
        dataset: Dataset name ("spinning_top", "jester", "movielens")
        game_name: For spinning_top dataset, the specific game name (e.g., "AlphaStar")
        observation_rate: Fraction of matrix entries to observe (0.0 to 1.0)
        split: Configuration for train/val/test split ratios
        seed: Random seed for reproducibility
        value_range: Expected range of matrix values, used for calibration metrics
    """

    dataset: str
    game_name: str | None = None
    observation_rate: float = 0.3
    split: SplitConfig = field(default_factory=SplitConfig)
    seed: int = 42
    value_range: tuple[float, float] = (-1.0, 1.0)

    def __post_init__(self):
        if not 0.0 < self.observation_rate <= 1.0:
            raise ValueError(
                f"observation_rate must be in (0, 1], got {self.observation_rate}"
            )
        if self.dataset not in ("spinning_top", "jester", "movielens"):
            raise ValueError(
                f"Unknown dataset: {self.dataset}. "
                f"Expected one of: spinning_top, jester, movielens"
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary for serialization."""
        d = asdict(self)
        d["split"] = asdict(self.split)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExperimentConfig":
        """Create config from dictionary."""
        d = d.copy()
        if "split" in d and isinstance(d["split"], dict):
            d["split"] = SplitConfig(**d["split"])
        if "value_range" in d and isinstance(d["value_range"], list):
            d["value_range"] = tuple(d["value_range"])
        return cls(**d)

    def to_json(self) -> str:
        """Serialize config to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "ExperimentConfig":
        """Create config from JSON string."""
        return cls.from_dict(json.loads(json_str))


@dataclass
class ExperimentResult:
    """Results from evaluating a matrix completion model.

    Attributes:
        train_rmse: RMSE on training set
        val_rmse: RMSE on validation set
        test_rmse: RMSE on test set
        train_mae: MAE on training set
        val_mae: MAE on validation set
        test_mae: MAE on test set
        val_ece: Expected Calibration Error on validation set
        test_ece: Expected Calibration Error on test set
        val_brier: Brier score on validation set
        test_brier: Brier score on test set
        config: The experiment configuration used
    """

    train_rmse: float
    val_rmse: float
    test_rmse: float
    train_mae: float
    val_mae: float
    test_mae: float
    val_ece: float
    test_ece: float
    val_brier: float
    test_brier: float
    config: ExperimentConfig

    def summary(self) -> str:
        """Return a formatted summary of the results."""
        lines = [
            "=" * 50,
            "Experiment Results",
            "=" * 50,
            f"Dataset: {self.config.dataset}",
        ]
        if self.config.game_name:
            lines.append(f"Game: {self.config.game_name}")
        lines.extend(
            [
                f"Observation rate: {self.config.observation_rate:.1%}",
                f"Seed: {self.config.seed}",
                "-" * 50,
                "Reconstruction Metrics:",
                f"  {'':12} {'Train':>10} {'Val':>10} {'Test':>10}",
                f"  {'RMSE':12} {self.train_rmse:>10.4f} {self.val_rmse:>10.4f} {self.test_rmse:>10.4f}",
                f"  {'MAE':12} {self.train_mae:>10.4f} {self.val_mae:>10.4f} {self.test_mae:>10.4f}",
                "-" * 50,
                "Calibration Metrics:",
                f"  {'':12} {'Val':>10} {'Test':>10}",
                f"  {'ECE':12} {self.val_ece:>10.4f} {self.test_ece:>10.4f}",
                f"  {'Brier':12} {self.val_brier:>10.4f} {self.test_brier:>10.4f}",
                "=" * 50,
            ]
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Convert results to dictionary."""
        return {
            "train_rmse": self.train_rmse,
            "val_rmse": self.val_rmse,
            "test_rmse": self.test_rmse,
            "train_mae": self.train_mae,
            "val_mae": self.val_mae,
            "test_mae": self.test_mae,
            "val_ece": self.val_ece,
            "test_ece": self.test_ece,
            "val_brier": self.val_brier,
            "test_brier": self.test_brier,
            "config": self.config.to_dict(),
        }
