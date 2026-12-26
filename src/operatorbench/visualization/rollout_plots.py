"""Plot numerical trajectories alongside autoregressive model predictions."""

from collections.abc import Mapping
from numbers import Integral
import os
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np
from operatorbench.utils import checked_output_path


def _trajectory(values, name):
    """Require one finite scalar field per forecast step."""
    values = np.asarray(values)
    if values.ndim != 3 or any(size == 0 for size in values.shape):
        raise ValueError(f"{name} must have shape (steps, height, width)")
    if values.dtype.kind not in "fiu":
        raise TypeError(f"{name} must contain real numbers")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite values")
    return values


def _frames(frames, count):
    """Select distinct, zero-based forecast steps."""
    if frames is None:
        return sorted({0, (count - 1) // 2, count - 1})
    frames = list(frames)
    if not frames:
        raise ValueError("frames must not be empty")
    if any(
        not isinstance(frame, Integral) or isinstance(frame, (bool, np.bool_))
        for frame in frames
    ):
        raise TypeError("frames must contain integers")
    if any(frame < 0 or frame >= count for frame in frames):
        raise ValueError("frames must be valid zero-based forecast steps")
    if len(set(frames)) != len(frames):
        raise ValueError("frames must not contain duplicates")
    return frames


def _comparison_arrays(reference, predictions):
    """Validate trajectories to be compared on the same grid and frames."""
    reference = _trajectory(reference, "reference")
    if not isinstance(predictions, Mapping) or not predictions:
        raise ValueError(
            "predictions must be a nonempty mapping of model names to arrays"
        )
    arrays = {}
    for name, values in predictions.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("prediction names must be nonblank strings")
        values = _trajectory(values, f"prediction {name!r}")
        if values.shape != reference.shape:
            raise ValueError(f"prediction {name!r} must match reference shape")
        arrays[name] = values
    return reference, arrays


def _check_first_frame(first_frame):
    if not isinstance(first_frame, Integral) or isinstance(
        first_frame, (bool, np.bool_)
    ):
        raise TypeError("first_frame must be an integer")
    if first_frame < 0:
        raise ValueError("first_frame must be nonnegative")


def _display_values(reference, arrays, frames, show_error):
    """Calculate shared field limits and signed errors for displayed frames."""
    fields = [reference, *arrays.values()]
    minimum = min(float(field[frames].min()) for field in fields)
    maximum = max(float(field[frames].max()) for field in fields)
    errors = {}
    if show_error:
        try:
            with np.errstate(over="raise", invalid="raise"):
                for name, values in arrays.items():
                    errors[name] = values[frames].astype(np.float64) - reference[
                        frames
                    ].astype(np.float64)
        except FloatingPointError as error:
            raise ValueError("displayed errors must be finite in float64") from error
    error_limit = max(
        (float(np.abs(error).max()) for error in errors.values()), default=0.0
    )
    if error_limit == 0:
        error_limit = 1.0
    return minimum, maximum, errors, error_limit


def plot_rollout_comparison(
    reference, predictions, *, frames=None, first_frame=0, show_error=False, title=None
):
    """Compare one numerical trajectory with one or more model rollouts.

    ``reference`` and every array in the ordered ``predictions`` mapping have
    shape (forecast steps, height, width). Select one channel before calling.
    ``frames`` contains zero-based rollout indices; by default, the first,
    middle and last available indices are shown. ``first_frame`` is the index
    of the first forecast in the original trajectory. The error, when shown,
    is model prediction minus numerical solution. All field panels share a
    color scale, as do all error panels. Return the figure and its axes; the
    caller owns and closes the figure.
    """
    reference, arrays = _comparison_arrays(reference, predictions)
    _check_first_frame(first_frame)
    if not isinstance(show_error, bool):
        raise TypeError("show_error must be a bool")
    frames = _frames(frames, len(reference))
    minimum, maximum, errors, error_limit = _display_values(
        reference, arrays, frames, show_error
    )

    columns_per_frame = 2 if show_error else 1
    figure, axes = plt.subplots(
        1 + len(arrays),
        len(frames) * columns_per_frame,
        figsize=(3 * len(frames) * columns_per_frame, 3 * (1 + len(arrays))),
        squeeze=False,
        layout="constrained",
    )
    for row, (name, field) in enumerate(
        [("Numerical solution", reference), *arrays.items()]
    ):
        for column, frame in enumerate(frames):
            field_axis = axes[row, column * columns_per_frame]
            field_axis.imshow(
                field[frame], origin="lower", cmap="RdBu_r", vmin=minimum, vmax=maximum
            )
            field_axis.set_xticks([])
            field_axis.set_yticks([])
            if column == 0:
                field_axis.set_ylabel(name)
            if row == 0:
                field_axis.set_title(
                    f"Field · step {frame + 1}\nframe {first_frame + frame}"
                )
            if show_error:
                error_axis = axes[row, column * 2 + 1]
                if row == 0:
                    error_axis.set_title(
                        f"Error · step {frame + 1}\nframe {first_frame + frame}"
                    )
                    error_axis.axis("off")
                else:
                    error_axis.imshow(
                        errors[name][column],
                        origin="lower",
                        cmap="PuOr",
                        vmin=-error_limit,
                        vmax=error_limit,
                    )
                    error_axis.set_xticks([])
                    error_axis.set_yticks([])
    if title is not None:
        figure.suptitle(title)
    return figure, axes


def save_rollout_gif(reference, prediction, path, *, first_frame, model_name):
    """Save all forecast frames with numerical, prediction and signed error panels.

    Fields use a common fixed color scale; errors use a fixed symmetric scale.
    The error is prediction minus numerical solution. The GIF is replaced only
    after all frames have been written.
    """
    from matplotlib.animation import PillowWriter

    reference, arrays = _comparison_arrays(reference, {model_name: prediction})
    _check_first_frame(first_frame)
    frames = list(range(len(reference)))
    low, high, errors, error_limit = _display_values(reference, arrays, frames, True)
    fields = (reference, arrays[model_name], errors[model_name])
    titles = (
        "Numerical solution",
        f"{model_name} prediction",
        "Prediction − numerical",
    )

    path = checked_output_path(path, root=Path(path).parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(9, 3), layout="constrained")
    images = []
    for index, (axis, field, title) in enumerate(zip(axes, fields, titles)):
        is_error = index == 2
        images.append(
            axis.imshow(
                field[0],
                origin="lower",
                cmap="PuOr" if is_error else "RdBu_r",
                vmin=-error_limit if is_error else low,
                vmax=error_limit if is_error else high,
            )
        )
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    heading = figure.suptitle("")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".gif", delete=False
        ) as file:
            temporary = Path(file.name)
        writer = PillowWriter(fps=5)
        with writer.saving(figure, str(temporary), dpi=80):
            for step in range(len(reference)):
                for image, field in zip(images, fields):
                    image.set_data(field[step])
                heading.set_text(
                    f"Forecast step {step + 1} · frame {first_frame + step}"
                )
                writer.grab_frame()
        checked_output_path(path, root=path.parent)
        os.replace(temporary, path)
    finally:
        plt.close(figure)
        if temporary is not None:
            temporary.unlink(missing_ok=True)
