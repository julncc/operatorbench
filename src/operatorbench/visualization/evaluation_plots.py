"""Render independent evaluation fields with their original observation times."""

import os
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
import numpy as np

from operatorbench.data.data_config import ForecastConfig
from operatorbench.data.trajectories import adapt_record
from operatorbench.utils import checked_output_path
from operatorbench.visualization.experiment_plots import save_figure
from operatorbench.visualization.rollout_plots import (
    _display_values,
    plot_rollout_comparison,
)


def save_evaluation_gif(reference, predictions, times, path, *, history, stride):
    """Animate sampled forecasts with their original step and observation time."""
    path = checked_output_path(path, root=Path(path).parent)
    frames = list(range(0, len(reference), stride))
    if frames[-1] != len(reference) - 1:
        frames.append(len(reference) - 1)
    _, _, errors, error_limit = _display_values(reference, predictions, frames, True)
    low, high = float(reference.min()), float(reference.max())
    figure, axes = plot_rollout_comparison(
        reference, predictions, frames=[0], first_frame=history, show_error=True
    )
    numerical = axes[0, 0].images[0]
    numerical.set_clim(low, high)
    for row in range(1, len(predictions) + 1):
        axes[row, 0].images[0].set_clim(low, high)
        axes[row, 1].images[0].set_clim(-error_limit, error_limit)
    heading = figure.suptitle("")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".gif", delete=False
        ) as file:
            temporary = Path(file.name)
        with PillowWriter(fps=5).saving(figure, str(temporary), dpi=80) as writer:
            for position, step in enumerate(frames):
                numerical.set_data(reference[step])
                for row, (name, prediction) in enumerate(predictions.items(), start=1):
                    axes[row, 0].images[0].set_data(prediction[step])
                    axes[row, 1].images[0].set_data(errors[name][position])
                axes[0, 0].set_title(f"Field · step {step + 1}\nframe {history + step}")
                axes[0, 1].set_title(f"Error · step {step + 1}\nframe {history + step}")
                heading.set_text(f"Time {times[step]:.4g}")
                writer.grab_frame()
        checked_output_path(path, root=path.parent)
        os.replace(temporary, path)
    finally:
        plt.close(figure)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_field_plots(
    output, records, predictions, fields, history, steps, count, gif_stride
):
    """Plot and animate numerical fields, predictions and signed errors."""
    task = ForecastConfig(fields=fields, history=history, frames=history + steps)
    for index, record in enumerate(records[:count]):
        trajectory = adapt_record(record, task)
        reference = trajectory.targets
        model_values = {
            name: np.load(path / f"trajectory-{index:04d}.npy", allow_pickle=False)
            for name, path in predictions.items()
        }
        for channel in range(reference.shape[-1]):
            channel_predictions = {
                name: values[..., channel] for name, values in model_values.items()
            }
            figure, _ = plot_rollout_comparison(
                reference[..., channel],
                channel_predictions,
                first_frame=history,
                show_error=True,
                title=f"Test trajectory {index + 1} · channel {channel}",
            )
            save_figure(
                figure,
                output / "plots" / f"trajectory-{index:04d}-channel-{channel:03d}.png",
            )
            times = trajectory.times[history:]
            save_evaluation_gif(
                reference[..., channel],
                channel_predictions,
                times,
                output
                / "plots"
                / "gifs"
                / "comparison"
                / f"trajectory-{index:04d}-channel-{channel:03d}.gif",
                history=history,
                stride=gif_stride,
            )
            for name, values in model_values.items():
                save_evaluation_gif(
                    reference[..., channel],
                    {name: values[..., channel]},
                    times,
                    output
                    / "plots"
                    / "gifs"
                    / predictions[name].name
                    / f"trajectory-{index:04d}-channel-{channel:03d}.gif",
                    history=history,
                    stride=gif_stride,
                )
