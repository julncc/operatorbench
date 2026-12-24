"""Autoregressive predictions and full-protocol training losses."""

from dataclasses import dataclass
import math
from numbers import Real

import torch
from torch.utils.checkpoint import checkpoint

from .metrics import relative_l2_per_step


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


@dataclass(frozen=True)
class RolloutLoss:
    """Batch-averaged task, weighted alignment and weighted velocity per step."""

    task: torch.Tensor
    alignment: torch.Tensor
    velocity: torch.Tensor

    @property
    def total(self):
        """Sum all loss components across the forecast steps."""
        total = self.task.sum() + self.alignment.sum() + self.velocity.sum()
        if not torch.isfinite(total):
            raise ValueError("rollout loss must be finite")
        return total


def _tensor(value, name, dimensions, *, finite=True):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must have float32 or float64 dtype")
    if value.ndim != dimensions or any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must have {dimensions} nonempty axes")
    if finite and not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values")


def _matching(prediction, target):
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    if prediction.dtype != target.dtype or prediction.device != target.device:
        raise ValueError("prediction and target must have the same dtype and device")


def _loss_per_step(prediction, target, kind):
    """Reduce (batch, time, ...) tensors to one batch mean per time step."""
    if kind == "mse":
        error = (prediction - target).flatten(start_dim=2)
        loss = error.square().mean(dim=(0, 2))
    elif kind == "relative_l2":
        return relative_l2_per_step(prediction, target)
    else:
        raise ValueError("kind must be relative_l2 or mse")
    if not torch.isfinite(loss).all():
        raise ValueError("step loss must be finite")
    return loss


def step_loss(prediction, target, kind):
    """Evaluate one batch of frames using ``relative_l2`` or ``mse``.

    Inputs have shape (batch, channel, height, width). Relative L2 is computed
    for each sample over all channels and pixels, then averaged over the batch.
    MSE is the mean over the batch, channels and pixels. A zero target norm is
    undefined for relative L2 and raises ValueError.
    """
    _tensor(prediction, "prediction", 4)
    _tensor(target, "target", 4)
    _matching(prediction, target)
    return _loss_per_step(prediction.unsqueeze(1), target.unsqueeze(1), kind)[0]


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
    _tensor(value, name, 4, finite=False)
    batch, _, height, width, channels = context.shape
    if value.shape != (batch, channels, height, width):
        raise ValueError(f"{name} must have shape (batch, channel, height, width)")
    if value.dtype != context.dtype or value.device != context.device:
        raise ValueError(f"{name} must have the context dtype and device")
    return value.permute(0, 2, 3, 1).unsqueeze(1)


def _check_predictions(predictions, history):
    """Report the first forecast step and batch sample with a nonfinite value."""
    _tensor(predictions, "predictions", 5, finite=False)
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
    _tensor(static_fields, "static_fields", 4, finite=False)
    batch, _, height, width, _ = context.shape
    if static_fields.shape[:3] != (batch, height, width):
        raise ValueError(
            "static_fields must have the context batch, height and width"
        )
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
    _tensor(context, "context", 5)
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
        _tensor(aligned, "aligned", 5)
    _tensor(velocity, "velocity", 1)
    return Rollout(predictions=predictions, aligned=aligned, velocity=velocity)


def rollout_loss(result, targets, kind, *, alignment_weight=0.0):
    """Calculate per-step losses for a rollout and its matching target frames.

    Task and alignment losses are batch means. Alignment is multiplied by the
    supplied alignment_weight; velocity is already weighted by the model. The
    total sums the three components over steps. Set alignment_weight to zero
    for FNO, SNO and transport-only pretraining.
    """
    if not isinstance(result, Rollout):
        raise TypeError("result must be a Rollout")
    _tensor(result.predictions, "predictions", 5)
    _tensor(targets, "targets", 5)
    _matching(result.predictions, targets)
    if not isinstance(alignment_weight, Real) or isinstance(alignment_weight, bool):
        raise TypeError("alignment_weight must be a real number")
    if not math.isfinite(alignment_weight) or alignment_weight < 0:
        raise ValueError("alignment_weight must be finite and nonnegative")
    if alignment_weight and result.aligned is None:
        raise ValueError("alignment_weight requires model alignment fields")
    if result.aligned is not None:
        _tensor(result.aligned, "aligned", 5)
        _matching(result.aligned, targets)
    _tensor(result.velocity, "velocity", 1)
    if result.velocity.shape[0] != targets.shape[1]:
        raise ValueError("velocity must contain one penalty per forecast step")
    if (
        result.velocity.dtype != targets.dtype
        or result.velocity.device != targets.device
    ):
        raise ValueError("velocity must have the target dtype and device")
    task = _loss_per_step(result.predictions, targets, kind)
    if alignment_weight:
        alignment = alignment_weight * _loss_per_step(result.aligned, targets, kind)
    else:
        alignment = targets.new_zeros(targets.shape[1])
    return RolloutLoss(task, alignment, result.velocity)
