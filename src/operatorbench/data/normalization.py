"""Fit channel scales from training data and reuse them without refitting.

Eager tensors and on-demand datasets share maximum-absolute scaling. Dataset
fitting checks the supplied training membership, reads each selected trajectory
once and keeps only channel statistics between reads. Applying a fitted scale
does not access the source, change role membership or clip held-out values.
"""

import torch

from datum.splits import FoldMembership

from operatorbench.data.batches import TrajectoryLayout
from operatorbench.data.trajectories import TrajectoryDataset


def copy_scale(scale):
    """Validate and copy one positive floating-point scale per channel."""
    if not isinstance(scale, torch.Tensor):
        raise TypeError("normalization_scale must be a torch.Tensor")
    if scale.ndim != 1 or scale.numel() == 0:
        raise ValueError("normalization_scale must contain one value per channel")
    if scale.dtype not in (torch.float32, torch.float64):
        raise TypeError("normalization_scale must use float32 or float64")
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("normalization_scale must be finite and positive")
    return scale.detach().clone()


def _layout(values):
    """Validate (trajectory, time, height, width, channel) floating-point data."""
    if not isinstance(values, torch.Tensor):
        raise TypeError("trajectories must be a torch.Tensor")
    if values.ndim != 5 or any(size == 0 for size in values.shape):
        raise ValueError("trajectories must have five nonempty axes")
    if values.dtype not in (torch.float32, torch.float64):
        raise TypeError("trajectories must use float32 or float64")


def _trajectories(values):
    _layout(values)
    if not torch.isfinite(values).all():
        raise ValueError("trajectories must contain finite values")


def _scale(scale, values):
    """Require one positive finite scale per channel on the input device."""
    if not isinstance(scale, torch.Tensor):
        raise TypeError("scale must be a torch.Tensor")
    if scale.shape != (values.shape[-1],):
        raise ValueError("scale must have one value per channel")
    if scale.dtype != values.dtype or scale.device != values.device:
        raise ValueError("scale must have the same dtype and device as trajectories")
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("scale values must be finite and positive")


def _channel_max_abs(values, label):
    """Reduce signed extrema without allocating a full absolute-value tensor."""
    minimum, maximum = torch.aminmax(values.reshape(-1, values.shape[-1]), dim=0)
    maxima = torch.maximum(minimum.abs(), maximum.abs())
    if not torch.isfinite(maxima).all():
        raise ValueError(f"{label} must contain finite values")
    return maxima


def _check_nonzero_max_abs(scale):
    """Require a usable divisor after all training observations contributed."""
    if (scale == 0).any():
        raise ValueError(
            "each training channel must have a nonzero maximum absolute value"
        )


def fit_max_abs(training):
    """Return the maximum absolute training value for each physical channel.

    ``training`` has shape (trajectory, time, height, width, channel). Fit only
    on trajectories assigned to the training role of the selected fold. Each
    channel must contain a nonzero value. Process one trajectory at a time to
    limit temporary memory; reshaping noncontiguous eager tensors may copy that
    trajectory. The caller owns the returned tensor, which keeps the input's
    dtype and device without retaining its autograd graph.
    """
    _layout(training)
    scale = torch.zeros(
        training.shape[-1], dtype=training.dtype, device=training.device
    )
    for trajectory in training.detach():
        maxima = _channel_max_abs(trajectory, "trajectories")
        torch.maximum(scale, maxima, out=scale)
    _check_nonzero_max_abs(scale)
    return scale


def _trajectory_max_abs(trajectory, layout):
    """Check one adapted record, returning only its small channel reduction."""
    label = f"training record {trajectory.ref.record_id!r}"
    if TrajectoryLayout.from_trajectory(trajectory) != layout:
        raise ValueError(
            f"{label} does not match the trajectory layout "
            "(shape, channels or coordinate units)"
        )
    return _channel_max_abs(torch.from_numpy(trajectory.values), label)


def fit_trajectory_max_abs(training, *, membership, layout):
    """Fit scales in one sequential pass over an explicit training dataset.

    Require a TrajectoryDataset whose references exactly match membership.train
    of the supplied FoldMembership, including order and group identities. Check
    this declaration before I/O; validation/test values are never read. The
    caller must supply the authoritative saved or official membership: this
    function does not discover splits or certify undeclared relationships.

    Each trajectory must match the shared TrajectoryLayout in shape, channel
    meaning and coordinate units. Physical coordinates and times may vary.
    Reduce every selected field and frame, including history and targets;
    observations outside task.frames and unselected fields do not contribute.

    Return an independent float32 CPU scale tensor for normalize/denormalize.
    Each channel must be nonzero somewhere in training. No trajectory is cached
    or changed: release its arrays before reading the next record, retaining
    only channel extrema. The contiguous adapter array shares storage with
    Torch, and signed extrema avoid a trajectory-sized absolute-value copy.
    Source I/O and adaptation costs remain those of the dataset's reader.

    Fit once during preparation and reuse the result for every batch and role.
    This function does not save statistics or attach them to a training run.
    """
    if not isinstance(training, TrajectoryDataset):
        raise TypeError("training must be a TrajectoryDataset")
    if not isinstance(membership, FoldMembership):
        raise TypeError("membership must be a FoldMembership")
    if not isinstance(layout, TrajectoryLayout):
        raise TypeError("layout must be a TrajectoryLayout")
    if training.references != membership.train:
        raise ValueError("training references must exactly match membership.train")
    scale = torch.zeros(layout.shape[-1], dtype=torch.float32, device="cpu")
    for index in range(len(training)):
        maxima = _trajectory_max_abs(training[index], layout)
        torch.maximum(scale, maxima, out=scale)
    _check_nonzero_max_abs(scale)
    return scale


def normalize(trajectories, scale):
    """Divide trajectories by their fitted channel scales without clipping."""
    _trajectories(trajectories)
    _scale(scale, trajectories)
    result = trajectories / scale
    if not torch.isfinite(result).all():
        raise ValueError("normalized trajectories must contain finite values")
    return result


def denormalize(trajectories, scale):
    """Restore normalized trajectories to their original channel units."""
    _trajectories(trajectories)
    _scale(scale, trajectories)
    result = trajectories * scale
    if not torch.isfinite(result).all():
        raise ValueError("denormalized trajectories must contain finite values")
    return result
