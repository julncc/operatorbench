"""Scale trajectory channels using only saved training trajectories."""

import torch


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


def fit_max_abs(training):
    """Return the maximum absolute training value for each physical channel.

    ``training`` has shape (trajectory, time, height, width, channel). Fit only
    on trajectories assigned to the training role of the selected fold. Each
    channel must contain a nonzero value. Process one trajectory at a time to
    limit temporary memory. The caller owns the returned tensor.
    """
    _layout(training)
    scale = torch.zeros(training.shape[-1], dtype=training.dtype, device=training.device)
    for trajectory in training.detach():
        if not torch.isfinite(trajectory).all():
            raise ValueError("trajectories must contain finite values")
        scale = torch.maximum(scale, trajectory.abs().amax(dim=(0, 1, 2)))
    if (scale == 0).any():
        raise ValueError("each training channel must have a nonzero maximum absolute value")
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
