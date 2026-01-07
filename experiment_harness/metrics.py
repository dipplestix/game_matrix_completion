"""Evaluation metrics for matrix completion."""

import numpy as np


def rmse(
    predictions: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Compute Root Mean Squared Error.

    Args:
        predictions: Predicted matrix values
        targets: Ground truth matrix values
        mask: Boolean mask indicating which entries to evaluate (optional)

    Returns:
        RMSE value
    """
    if mask is None:
        mask = np.ones_like(predictions, dtype=bool)

    diff = predictions[mask] - targets[mask]
    return float(np.sqrt(np.mean(diff**2)))


def mae(
    predictions: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Compute Mean Absolute Error.

    Args:
        predictions: Predicted matrix values
        targets: Ground truth matrix values
        mask: Boolean mask indicating which entries to evaluate (optional)

    Returns:
        MAE value
    """
    if mask is None:
        mask = np.ones_like(predictions, dtype=bool)

    diff = predictions[mask] - targets[mask]
    return float(np.mean(np.abs(diff)))


def _to_probability(
    values: np.ndarray,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> np.ndarray:
    """Convert values from a given range to [0, 1] probabilities.

    Args:
        values: Values to convert
        value_range: (min, max) of the original value range

    Returns:
        Values mapped to [0, 1]
    """
    min_val, max_val = value_range
    # Linear mapping: (value - min) / (max - min)
    probs = (values - min_val) / (max_val - min_val)
    return np.clip(probs, 0.0, 1.0)


def expected_calibration_error(
    predictions: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
    n_bins: int = 10,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> float:
    """Compute Expected Calibration Error (ECE).

    ECE measures how well predicted probabilities match actual outcomes.
    For matrix completion, we interpret values as win rates (probabilities)
    and measure calibration.

    Args:
        predictions: Predicted matrix values
        targets: Ground truth matrix values
        mask: Boolean mask indicating which entries to evaluate
        n_bins: Number of bins for calibration calculation
        value_range: (min, max) range of values, used to map to [0, 1]

    Returns:
        ECE value (lower is better, 0 is perfectly calibrated)
    """
    if mask is None:
        mask = np.ones_like(predictions, dtype=bool)

    # Convert to probabilities
    pred_probs = _to_probability(predictions[mask], value_range)
    true_probs = _to_probability(targets[mask], value_range)

    # Bin predictions
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(pred_probs, bin_boundaries) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    ece = 0.0
    n_samples = len(pred_probs)

    for i in range(n_bins):
        in_bin = bin_indices == i
        if in_bin.sum() > 0:
            bin_size = in_bin.sum()
            avg_confidence = pred_probs[in_bin].mean()
            avg_accuracy = true_probs[in_bin].mean()
            ece += (bin_size / n_samples) * abs(avg_confidence - avg_accuracy)

    return float(ece)


def brier_score(
    predictions: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> float:
    """Compute Brier Score for probabilistic predictions.

    The Brier score is the mean squared error between predicted probabilities
    and actual outcomes. For continuous targets (like win rates), we treat
    both predictions and targets as probabilities.

    Args:
        predictions: Predicted matrix values
        targets: Ground truth matrix values
        mask: Boolean mask indicating which entries to evaluate
        value_range: (min, max) range of values, used to map to [0, 1]

    Returns:
        Brier score (lower is better, 0 is perfect)
    """
    if mask is None:
        mask = np.ones_like(predictions, dtype=bool)

    # Convert to probabilities
    pred_probs = _to_probability(predictions[mask], value_range)
    true_probs = _to_probability(targets[mask], value_range)

    # Brier score = mean squared error of probabilities
    return float(np.mean((pred_probs - true_probs) ** 2))


def compute_all_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
    value_range: tuple[float, float] = (-1.0, 1.0),
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute all metrics at once.

    Args:
        predictions: Predicted matrix values
        targets: Ground truth matrix values
        mask: Boolean mask indicating which entries to evaluate
        value_range: (min, max) range of values for calibration metrics
        n_bins: Number of bins for ECE calculation

    Returns:
        Dictionary with all metric values
    """
    return {
        "rmse": rmse(predictions, targets, mask),
        "mae": mae(predictions, targets, mask),
        "ece": expected_calibration_error(
            predictions, targets, mask, n_bins, value_range
        ),
        "brier": brier_score(predictions, targets, mask, value_range),
    }


def reliability_diagram_data(
    predictions: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
    n_bins: int = 10,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> dict:
    """Get data for plotting a reliability diagram.

    Args:
        predictions: Predicted matrix values
        targets: Ground truth matrix values
        mask: Boolean mask indicating which entries to evaluate
        n_bins: Number of bins
        value_range: (min, max) range of values

    Returns:
        Dictionary with 'bin_centers', 'bin_accuracies', 'bin_counts'
    """
    if mask is None:
        mask = np.ones_like(predictions, dtype=bool)

    pred_probs = _to_probability(predictions[mask], value_range)
    true_probs = _to_probability(targets[mask], value_range)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
    bin_indices = np.digitize(pred_probs, bin_boundaries) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    bin_accuracies = []
    bin_confidences = []
    bin_counts = []

    for i in range(n_bins):
        in_bin = bin_indices == i
        count = in_bin.sum()
        bin_counts.append(count)
        if count > 0:
            bin_accuracies.append(true_probs[in_bin].mean())
            bin_confidences.append(pred_probs[in_bin].mean())
        else:
            bin_accuracies.append(np.nan)
            bin_confidences.append(np.nan)

    return {
        "bin_centers": bin_centers,
        "bin_confidences": np.array(bin_confidences),
        "bin_accuracies": np.array(bin_accuracies),
        "bin_counts": np.array(bin_counts),
    }
