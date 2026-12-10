"""Lightning training for full autoregressive trajectory rollouts."""

import math
from numbers import Real
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch
from torch import nn

from .batches import make_loaders
from .losses import rollout, rollout_loss
from .metrics import relative_l2_full
from .normalization import copy_scale, denormalize, normalize


def _check_gradients(model):
    """Reject nonfinite gradients or a norm that would break gradient clipping."""
    gradients = [
        (name, parameter.grad.detach())
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    ]
    if not gradients:
        return
    norms = torch.stack([torch.linalg.vector_norm(value) for _, value in gradients])
    total = torch.linalg.vector_norm(norms)
    if torch.isfinite(total):
        return
    invalid = []
    for (name, value), norm in zip(gradients, norms):
        if not torch.isfinite(norm):
            count = int((~torch.isfinite(value)).sum().item())
            invalid.append(f"{name} ({count} nonfinite values)")
    detail = ", ".join(invalid) if invalid else "all parameter norms are finite"
    raise ValueError(f"gradient norm is nonfinite before optimizer update: {detail}")


class TrajectoryData(pl.LightningDataModule):
    """Create one disjoint trajectory shard per Lightning process."""

    def __init__(self, case, *, batch_size, workers, seed):
        super().__init__()
        self.case = case
        self.batch_size = batch_size
        self.workers = workers
        self.seed = seed
        self.loaders = None

    def setup(self, stage):
        self.loaders = make_loaders(
            self.case,
            batch_size=self.batch_size,
            workers=self.workers,
            seed=self.seed,
            world_size=self.trainer.world_size,
            rank=self.trainer.global_rank,
        )

    def train_dataloader(self):
        return self.loaders.train

    def val_dataloader(self):
        return self.loaders.val

    def test_dataloader(self):
        return self.loaders.test


class RolloutTraining(pl.LightningModule):
    """Train a model on whole differentiable rollouts.

    ``loss`` is ``relative_l2`` or ``mse``. LSNO's configured ``w_align`` and
    already-weighted velocity penalty are included. The model is optimized with
    Adam and an epoch-based StepLR. Nonfinite gradients and gradient norms stop
    training before clipping or an optimizer update. This module implements
    joint training; it does not perform transport-only pretraining. When
    ``normalization_scale`` is supplied, inputs and targets are divided by the
    per-channel training scales for rollout and loss. Validation and test
    relative L2 are computed after restoring predictions to physical units.
    The supplied scale is stored in the Lightning checkpoint.
    """

    def __init__(
        self,
        model,
        *,
        loss,
        learning_rate=0.001,
        weight_decay=0.0001,
        scheduler_step=100,
        scheduler_gamma=0.5,
        checkpoint_steps=True,
        normalization_scale=None,
    ):
        super().__init__()
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if loss not in ("relative_l2", "mse"):
            raise ValueError("loss must be relative_l2 or mse")
        for name, value, allow_zero in (
            ("learning_rate", learning_rate, False),
            ("weight_decay", weight_decay, True),
            ("scheduler_gamma", scheduler_gamma, False),
        ):
            if not isinstance(value, Real) or isinstance(value, bool):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
                requirement = "nonnegative" if allow_zero else "positive"
                raise ValueError(f"{name} must be finite and {requirement}")
        if not isinstance(scheduler_step, int) or isinstance(scheduler_step, bool):
            raise TypeError("scheduler_step must be an integer")
        if scheduler_step < 1:
            raise ValueError("scheduler_step must be positive")
        if not isinstance(checkpoint_steps, bool):
            raise TypeError("checkpoint_steps must be a bool")
        if getattr(model, "warp_only", False):
            raise ValueError("joint training requires warp_only=False")
        if normalization_scale is not None:
            normalization_scale = copy_scale(normalization_scale)
        self.register_buffer("normalization_scale", normalization_scale)
        self.model = model
        self.loss = loss
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.scheduler_step = scheduler_step
        self.scheduler_gamma = float(scheduler_gamma)
        self.checkpoint_steps = checkpoint_steps
        self.alignment_weight = getattr(model, "w_align", 0.0)

    def forward(self, inputs):
        return self.model(inputs)

    def on_before_optimizer_step(self, optimizer):
        """Check gradients after distributed reduction and before clipping."""
        _check_gradients(self.model)

    def _normalize_batch(self, batch):
        """Scale both the history and targets with the same saved statistics."""
        context, targets = batch
        if self.normalization_scale is None:
            return context, targets
        return (
            normalize(context, self.normalization_scale),
            normalize(targets, self.normalization_scale),
        )

    def training_step(self, batch, batch_idx):
        context, targets = self._normalize_batch(batch)
        result = rollout(
            self.model,
            context,
            targets.shape[1],
            checkpoint_steps=self.checkpoint_steps,
        )
        losses = rollout_loss(
            result, targets, self.loss, alignment_weight=self.alignment_weight
        )
        total = losses.total
        batch_size = context.shape[0]
        self.log(
            "train/loss",
            total,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(
            "train/task_per_step",
            losses.task.mean(),
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(
            "train/alignment_per_step",
            losses.alignment.mean(),
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(
            "train/velocity_per_step",
            losses.velocity.mean(),
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        return total

    def _evaluate(self, batch, role):
        physical_targets = batch[1]
        context, targets = self._normalize_batch(batch)
        result = rollout(self.model, context, targets.shape[1])
        losses = rollout_loss(result, targets, self.loss)
        predictions = result.predictions
        if self.normalization_scale is not None:
            predictions = denormalize(predictions, self.normalization_scale)
        error = relative_l2_full(predictions, physical_targets)
        self.log(
            f"{role}/task_per_step",
            losses.task.mean(),
            on_step=False,
            on_epoch=True,
            batch_size=context.shape[0],
            sync_dist=True,
        )
        self.log(
            f"{role}/relative_l2_full",
            error,
            on_step=False,
            on_epoch=True,
            batch_size=context.shape[0],
            sync_dist=True,
        )

    def validation_step(self, batch, batch_idx):
        self._evaluate(batch, "val")

    def test_step(self, batch, batch_idx):
        self._evaluate(batch, "test")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.scheduler_step, gamma=self.scheduler_gamma
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


def make_trainer(
    *,
    output_dir,
    accelerator,
    devices,
    strategy="auto",
    max_epochs=500,
    gradient_clip_val=10.0,
):
    """Create a float32 trainer that keeps the supplied distributed samplers.

    The trainer logs epoch metrics to CSV and saves the latest Lightning
    checkpoint. The checkpoint contains optimizer and scheduler state; restore
    it with an identically configured model and data module. No early stopping
    or validation-based checkpoint selection is applied.
    """
    output_dir = Path(output_dir)
    logger = CSVLogger(save_dir=str(output_dir), name="logs")
    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        save_last=True,
        save_top_k=0,
        every_n_epochs=1,
    )
    return pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        max_epochs=max_epochs,
        precision="32-true",
        use_distributed_sampler=False,
        gradient_clip_val=gradient_clip_val,
        gradient_clip_algorithm="norm",
        default_root_dir=str(output_dir),
        logger=logger,
        callbacks=[checkpoint_callback],
        num_sanity_val_steps=0,
    )
