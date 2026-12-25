"""Autoregressive model execution with differentiable prediction feedback.

Rollout owns the prediction sequence and optional transport outputs. Training
and evaluation share this execution path; task and transport objectives are
computed separately by the losses module.
"""

from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from operatorbench.utils import validate_float_tensor


@dataclass(frozen=True)
class Rollout:
    """Predicted frames and optional transport information for each step.

    predictions and aligned are (batch, time, height, width, channel).
    velocity is the already-weighted scalar penalty at each step. aligned is
    None for models without a transport alignment field.
    """

    predictions: torch.Tensor
    aligned: torch.Tensor | None
    velocity: torch.Tensor


def _model_output(model, inputs, checkpoint_steps):
    if checkpoint_steps:
        result = checkpoint(model, inputs, use_reentrant=False)
    else:
        result = model(inputs)
    if isinstance(result, torch.Tensor):
        return result, None, inputs.new_zeros(())
    if (
        not isinstance(result, tuple)
        or len(result) != 2
        or not isinstance(result[1], dict)
    ):
        raise TypeError("model must return a tensor or a (prediction, auxiliary) tuple")
    prediction, auxiliary = result
    if "reg" not in auxiliary:
        raise ValueError("model auxiliary output must contain reg")
    velocity = auxiliary["reg"]
    if not isinstance(velocity, torch.Tensor) or velocity.ndim != 0:
        raise TypeError("model reg must be a scalar tensor")
    if velocity.dtype != inputs.dtype or velocity.device != inputs.device:
        raise ValueError("model reg must have the input dtype and device")
    return prediction, auxiliary.get("z_last"), velocity


def _frame(value, context, name):
    validate_float_tensor(value, name, 4, finite=False)
    batch, _, height, width, channels = context.shape
    if value.shape != (batch, channels, height, width):
        raise ValueError(f"{name} must have shape (batch, channel, height, width)")
    if value.dtype != context.dtype or value.device != context.device:
        raise ValueError(f"{name} must have the context dtype and device")
    return value.permute(0, 2, 3, 1).unsqueeze(1)


def _check_predictions(predictions, history):
    """Report the first forecast step and batch sample with a nonfinite value."""
    validate_float_tensor(predictions, "predictions", 5, finite=False)
    if torch.isfinite(predictions).all():
        return
    invalid = ~torch.isfinite(predictions).flatten(start_dim=2).all(dim=2)
    step, sample = torch.nonzero(invalid.transpose(0, 1), as_tuple=False)[0].tolist()
    frame = predictions[sample, step]
    nan_count = torch.isnan(frame).sum().item()
    infinity_count = torch.isinf(frame).sum().item()
    raise ValueError(
        "predictions must contain finite values; "
        f"first nonfinite forecast step {step + 1}, "
        f"trajectory frame {history + step} (zero-based), "
        f"batch sample {sample} (zero-based), "
        f"NaN={nan_count}, Inf={infinity_count}"
    )


def _static_inputs(static_fields, context):
    """Validate spatial conditioning once and put its channels before space."""
    if static_fields is None:
        return None
    validate_float_tensor(static_fields, "static_fields", 4, finite=False)
    batch, _, height, width, _ = context.shape
    if static_fields.shape[:3] != (batch, height, width):
        raise ValueError("static_fields must have the context batch, height and width")
    if static_fields.dtype != context.dtype or static_fields.device != context.device:
        raise ValueError("static_fields must have the context dtype and device")
    if not torch.isfinite(static_fields).all():
        raise ValueError("static_fields must contain finite values")
    return static_fields.permute(0, 3, 1, 2)


def rollout(model, context, steps, *, checkpoint_steps=False, static_fields=None):
    """Forecast consecutive frames autoregressively without detaching feedback.

    context is (batch, history, height, width, channel). A model receives
    (batch, history * channel + static_channels, height, width), with dynamic
    channels ordered by time then channel followed by optional static channels.
    It returns either a prediction or (prediction, auxiliary). ``static_fields``
    is (batch, height, width, static_channels) with the context dtype and device.
    Static channels are appended once per model input, remain unchanged across
    steps, and are never predicted. LSNO supplies
    auxiliary['z_last'] and its already-weighted auxiliary['reg'] penalty.
    Set checkpoint_steps=True to recompute model steps during backpropagation.
    This function does not change the model's train/eval mode or gradient mode.
    """
    validate_float_tensor(context, "context", 5)
    if not isinstance(steps, int) or isinstance(steps, bool):
        raise TypeError("steps must be an integer")
    if steps < 1:
        raise ValueError("steps must be positive")
    if not isinstance(checkpoint_steps, bool):
        raise TypeError("checkpoint_steps must be a bool")
    static_inputs = _static_inputs(static_fields, context)
    predictions, alignments, penalties = [], [], []
    window = context
    has_alignment = None
    for _ in range(steps):
        batch, history, height, width, channels = window.shape
        inputs = window.permute(0, 1, 4, 2, 3).reshape(
            batch, history * channels, height, width
        )
        if static_inputs is not None:
            inputs = torch.cat((inputs, static_inputs), dim=1)
        prediction, aligned, velocity = _model_output(model, inputs, checkpoint_steps)
        frame = _frame(prediction, context, "prediction")
        if has_alignment is None:
            has_alignment = aligned is not None
        elif has_alignment != (aligned is not None):
            raise ValueError("model alignment output must be consistent across steps")
        if aligned is not None:
            alignments.append(_frame(aligned, context, "z_last"))
        predictions.append(frame)
        penalties.append(velocity)
        window = torch.cat((window[:, 1:], frame), dim=1)
    predictions = torch.cat(predictions, dim=1)
    aligned = torch.cat(alignments, dim=1) if has_alignment else None
    velocity = torch.stack(penalties)
    _check_predictions(predictions, context.shape[1])
    if aligned is not None:
        validate_float_tensor(aligned, "aligned", 5)
    validate_float_tensor(velocity, "velocity", 1)
    return Rollout(predictions=predictions, aligned=aligned, velocity=velocity)
