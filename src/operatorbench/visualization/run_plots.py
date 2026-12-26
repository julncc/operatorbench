"""Render saved epoch metrics and physical-unit experiment predictions.

The coordinator supplies predictions and their references. These functions do
not load models, select checkpoints, read source records or launch training.
"""

import csv
import math

from operatorbench.visualization.experiment_plots import (
    JOINT_LOSS_METRICS,
    PRETRAINING_METRICS,
    plot_loss_curves,
    plot_pretraining_curves,
    save_figure,
)
from operatorbench.visualization.rollout_plots import (
    plot_rollout_comparison,
    save_rollout_gif,
)


def _epoch_series(directory, metrics, epoch_anchors):
    """Replace older tails from each version's first anchored epoch."""
    series = {name: {} for name in metrics}
    files = sorted(
        directory.glob("version_*/metrics.csv"),
        key=lambda path: int(path.parent.name.removeprefix("version_")),
    )
    for path in files:
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        training_epochs = [
            int(row["epoch"])
            for row in rows
            if row.get("epoch") and any(row.get(name) for name in epoch_anchors)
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
    return series


def pretraining_series(directory):
    """Read the independent pretraining history; absent logs give empty series.

    Any present pretraining history must contain all three diagnostics on the
    same epochs. A resumed version replaces only its stage's previous tail.
    """
    series = _epoch_series(
        directory / "pretraining" / "metrics",
        PRETRAINING_METRICS,
        tuple(PRETRAINING_METRICS),
    )
    if any(series.values()):
        epochs = set(series["pretrain/loss"])
        if not epochs or any(set(values) != epochs for values in series.values()):
            raise ValueError(
                f"pretraining diagnostics must contain matching epoch axes in {directory}"
            )
    return series


def loss_series(directory):
    """Read joint and optional pretraining histories with independent resumes."""
    series = _epoch_series(
        directory / "metrics",
        JOINT_LOSS_METRICS,
        ("train/task_per_step",),
    )
    if not series["train/task_per_step"] or not series["val/task_per_step"]:
        raise ValueError(f"training and validation metrics not found in {directory}")
    series.update(pretraining_series(directory))
    return series


def save_loss_plot(directory, loss):
    """Save joint loss curves and any recorded pretraining diagnostics."""
    series = loss_series(directory)
    figure, _ = plot_loss_curves(series, loss)
    save_figure(figure, directory / "plots" / "loss.png")
    if series["pretrain/loss"]:
        figure, _ = plot_pretraining_curves(series, loss)
        save_figure(figure, directory / "plots" / "pretraining.png")


def save_pretraining_plot(directory, loss):
    """Save completed pretraining diagnostics without requiring joint logs."""
    series = pretraining_series(directory)
    if not series["pretrain/loss"]:
        raise ValueError(f"pretraining metrics not found in {directory}")
    figure, _ = plot_pretraining_curves(series, loss)
    save_figure(figure, directory / "plots" / "pretraining.png")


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
