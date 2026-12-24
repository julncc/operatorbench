"""Plot and save figures from experiment metrics."""

import os
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt


def plot_loss_curves(series, loss_name):
    """Plot per-step prediction loss and full-rollout validation relative L2.

    ``series`` maps metric names to epoch/value mappings. Return the figure and
    axes; the caller owns and closes the figure.
    """
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, label in (
        ("train/task_per_step", "Train"),
        ("val/task_per_step", "Validation"),
    ):
        points = sorted(series[name].items())
        axes[0].plot([p[0] for p in points], [p[1] for p in points], label=label)
    axes[0].set_title("Prediction loss per forecast step")
    axes[0].set_ylabel(loss_name)
    axes[0].legend()
    points = sorted(series["val/relative_l2_full"].items())
    if points:
        axes[1].plot([p[0] for p in points], [p[1] for p in points])
    axes[1].set_title("Validation full-rollout relative L2")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(True, alpha=0.3)
    return figure, axes


def save_figure(figure, path):
    """Publish a complete PNG and close its Matplotlib figure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".png", delete=False
        ) as file:
            temporary = Path(file.name)
        figure.savefig(temporary, format="png")
        os.replace(temporary, path)
    finally:
        plt.close(figure)
        if temporary is not None:
            temporary.unlink(missing_ok=True)
