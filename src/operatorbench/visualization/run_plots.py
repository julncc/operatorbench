"""Render saved epoch metrics and physical-unit experiment predictions.

The coordinator supplies predictions and their references. These functions do
not load models, select checkpoints, read source records or launch training.
"""

import csv
import math

from operatorbench.visualization.experiment_plots import plot_loss_curves, save_figure
from operatorbench.visualization.rollout_plots import (
    plot_rollout_comparison,
    save_rollout_gif,
)


def loss_series(directory):
    """Read epoch metrics, replacing interrupted epochs with resumed values."""
    metrics = ("train/task_per_step", "val/task_per_step", "val/relative_l2_full")
    series = {name: {} for name in metrics}
    files = sorted(
        (directory / "metrics").glob("version_*/metrics.csv"),
        key=lambda path: int(path.parent.name.removeprefix("version_")),
    )
    for path in files:
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        training_epochs = [
            int(row["epoch"])
            for row in rows
            if row.get("epoch") and row.get("train/task_per_step")
        ]
        if not training_epochs:
            continue
        first_epoch = min(training_epochs)
        for values in series.values():
            for epoch in list(values):
                if epoch >= first_epoch:
                    del values[epoch]
        for row in rows:
            if not row.get("epoch"):
                continue
            epoch = int(row["epoch"])
            for name in metrics:
                if row.get(name):
                    value = float(row[name])
                    if not math.isfinite(value):
                        raise ValueError(f"nonfinite {name} in {path}")
                    series[name][epoch] = value
    if not series["train/task_per_step"] or not series["val/task_per_step"]:
        raise ValueError(f"training and validation metrics not found in {directory}")
    return series


def save_loss_plot(directory, loss):
    """Save the training and validation curves for one run."""
    figure, _ = plot_loss_curves(loss_series(directory), loss)
    save_figure(figure, directory / "plots" / "loss.png")


def save_prediction_plots(
    reference, prediction, output, *, index, history, model_name, title
):
    """Save each dynamic channel of one inspected trajectory as a PNG and GIF."""
    for channel in range(reference.shape[-1]):
        figure, _ = plot_rollout_comparison(
            reference[..., channel],
            {model_name: prediction[..., channel]},
            first_frame=history,
            show_error=True,
            title=title,
        )
        path = output / f"trajectory-{index:03d}-channel-{channel:03d}.png"
        save_figure(figure, path)
        save_rollout_gif(
            reference[..., channel],
            prediction[..., channel],
            path.with_suffix(".gif"),
            first_frame=history,
            model_name=model_name.upper(),
        )


def save_comparison_plots(reference, predictions, output, *, history, title):
    """Save each dynamic channel of a shared trajectory across model predictions."""
    for channel in range(reference.shape[-1]):
        fields = {name: value[..., channel] for name, value in predictions.items()}
        figure, _ = plot_rollout_comparison(
            reference[..., channel],
            fields,
            first_frame=history,
            show_error=True,
            title=title,
        )
        save_figure(figure, output / f"channel-{channel:03d}.png")
