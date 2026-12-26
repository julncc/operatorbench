"""Summarize physical-unit forecast errors and final-frame field statistics.

Each trajectory contributes equally. Standard deviations describe population
variation across trajectories, rather than variation between spatial pixels.
"""

import numpy as np


def final_statistics(prediction, reference):
    """Return means and population standard deviations of final-frame statistics.

    Each trajectory's peak ratio averages its per-channel ratios over channels
    with nonzero reference peaks. A zero reference channel has no defined peak
    ratio and is excluded from that diagnostic, independently of its prediction.
    Mean square and forecast error metrics still include every channel. An
    entirely zero reference frame has no peak ratio and is rejected.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if prediction.shape != reference.shape or prediction.ndim != 4:
        raise ValueError(
            "final predictions and references must match (trajectory, height, width, channel)"
        )
    if not np.isfinite(prediction).all() or not np.isfinite(reference).all():
        raise ValueError("final predictions and references must be finite")
    true_peak = np.max(np.abs(reference), axis=(1, 2))
    nonzero_reference = true_peak > 0
    channel_counts = nonzero_reference.sum(axis=1)
    if np.any(channel_counts == 0):
        raise ValueError("peak ratio is undefined for an all-zero reference frame")
    predicted_peak = np.max(np.abs(prediction), axis=(1, 2))
    squares = np.mean(prediction**2, axis=(1, 2, 3))
    channel_ratios = np.zeros_like(true_peak)
    np.divide(
        predicted_peak,
        true_peak,
        out=channel_ratios,
        where=nonzero_reference,
    )
    ratios = channel_ratios.sum(axis=1) / channel_counts
    return {
        "mean_square": float(np.mean(squares)),
        "mean_square_std": float(np.std(squares)),
        "peak_ratio": float(np.mean(ratios)),
        "peak_ratio_std": float(np.std(ratios)),
    }


def summarize_forecasts(errors, final_predictions, final_references):
    """Aggregate per-step errors and final fields from the same trajectories."""
    errors = np.stack(errors)
    final_predictions = np.stack(final_predictions)
    final_references = np.stack(final_references)
    stats = final_statistics(final_predictions, final_references)
    reference_squares = np.mean(
        final_references.astype(np.float64) ** 2, axis=(1, 2, 3)
    )
    stats.update(
        errors=errors.mean(axis=0),
        error_std=errors.std(axis=0),
        reference_mean_square=float(reference_squares.mean()),
        reference_mean_square_std=float(reference_squares.std()),
    )
    return stats
