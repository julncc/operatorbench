"""Plot numerical trajectories alongside autoregressive model predictions."""

from collections.abc import Mapping
from numbers import Integral

import matplotlib.pyplot as plt
import numpy as np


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
    if not isinstance(first_frame, Integral) or isinstance(
        first_frame, (bool, np.bool_)
    ):
        raise TypeError("first_frame must be an integer")
    if first_frame < 0:
        raise ValueError("first_frame must be nonnegative")
    if not isinstance(show_error, bool):
        raise TypeError("show_error must be a bool")
    frames = _frames(frames, len(reference))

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

    columns_per_frame = 2 if show_error else 1
    figure, axes = plt.subplots(
        len(fields),
        len(frames) * columns_per_frame,
        figsize=(3 * len(frames) * columns_per_frame, 3 * len(fields)),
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
