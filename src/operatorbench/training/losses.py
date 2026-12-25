"""Task and transport objectives for predicted frames and complete rollouts.

This module reduces existing predictions to losses. Autoregressive model
execution and the Rollout result type belong to the rollout module.
"""

from dataclasses import dataclass
import math
from numbers import Real

import torch

from operatorbench.training.metrics import relative_l2_per_step
from operatorbench.training.rollout import Rollout
from operatorbench.utils import validate_float_tensor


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
    validate_float_tensor(prediction, "prediction", 4)
    validate_float_tensor(target, "target", 4)
    _matching(prediction, target)
    return _loss_per_step(prediction.unsqueeze(1), target.unsqueeze(1), kind)[0]


def rollout_loss(result, targets, kind, *, alignment_weight=0.0):
    """Calculate per-step losses for a rollout and its matching target frames.

    Task and alignment losses are batch means. Alignment is multiplied by the
    supplied alignment_weight; velocity is already weighted by the model. The
    total sums the three components over steps. Set alignment_weight to zero
    for FNO, SNO and transport-only pretraining.
    """
    if not isinstance(result, Rollout):
        raise TypeError("result must be a Rollout")
    validate_float_tensor(result.predictions, "predictions", 5)
    validate_float_tensor(targets, "targets", 5)
    _matching(result.predictions, targets)
    if not isinstance(alignment_weight, Real) or isinstance(alignment_weight, bool):
        raise TypeError("alignment_weight must be a real number")
    if not math.isfinite(alignment_weight) or alignment_weight < 0:
        raise ValueError("alignment_weight must be finite and nonnegative")
    if alignment_weight and result.aligned is None:
        raise ValueError("alignment_weight requires model alignment fields")
    if result.aligned is not None:
        validate_float_tensor(result.aligned, "aligned", 5)
        _matching(result.aligned, targets)
    validate_float_tensor(result.velocity, "velocity", 1)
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
