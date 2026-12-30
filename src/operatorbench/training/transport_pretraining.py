"""Train LSNO's transport on every one-step training window."""

import math
from numbers import Real

import lightning.pytorch as pl
import torch

from operatorbench.training.losses import rollout_loss
from operatorbench.training.rollout import rollout
from operatorbench.models import LSNO
from operatorbench.data.normalization import copy_scale, normalize
from operatorbench.training.rollout_training import (
    TrajectoryData,
    _check_gradients,
    _restore_drift_optimizer,
    make_trainer,
)


class PretrainingData(pl.LightningDataModule):
    """Expose only train-role one-step windows of an eager or on-demand case.

    The common trajectory loader retains source membership, static conditioning,
    lazy read sharing, distributed padding and execution controls. Pretraining
    always uses every valid one-step start, independent of the joint-training
    rollout length and stride. Setup checks held-out metadata for separation;
    held-out trajectories are never iterated or used as pretraining examples.
    """

    def __init__(
        self,
        case,
        *,
        batch_size,
        workers,
        seed,
        pin_memory=False,
        persistent_workers=None,
        prefetch_factor=1,
        multiprocessing_context=None,
    ):
        super().__init__()
        self.case = case
        self._trajectory_data = TrajectoryData(
            case,
            batch_size=batch_size,
            workers=workers,
            seed=seed,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
            multiprocessing_context=multiprocessing_context,
            rollout_steps=1,
            window_stride=1,
        )
        self.loader = None

    def setup(self, stage):
        self._trajectory_data.trainer = self.trainer
        self._trajectory_data.setup(stage)
        self.loader = self._trajectory_data.train_dataloader()

    def train_dataloader(self):
        return self.loader


class TransportPretraining(pl.LightningModule):
    """Optimize only LSNO's warp with a one-step teacher-forced objective.

    The supplied model is changed in place: warp_only becomes True and its core
    parameters are frozen before Lightning constructs distributed workers. After
    fitting, call joint_model() to restore the core's original requires_grad
    flags, set warp_only=False and obtain the model for joint training.

    The objective is the selected step loss plus the model's already-weighted
    velocity penalty. If supplied, normalization_scale applies the saved
    training-fitted channel scales to both history and target. Optional static
    fields condition transport without being normalized, transported or scored.
    Adam has no weight decay or scheduler in this stage. Nonfinite gradients or
    gradient norms stop training before the optimizer can change the warp parameters.
    """

    def __init__(self, model, *, loss, learning_rate=0.001, normalization_scale=None):
        super().__init__()
        if not isinstance(model, LSNO):
            raise TypeError("model must be an LSNO")
        if model.warp_only:
            raise ValueError("model must start with warp_only=False")
        if loss not in ("relative_l2", "mse"):
            raise ValueError("loss must be relative_l2 or mse")
        if not isinstance(learning_rate, Real) or isinstance(learning_rate, bool):
            raise TypeError("learning_rate must be a real number")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not any(parameter.requires_grad for parameter in model.warp.parameters()):
            raise ValueError("model.warp must have trainable parameters")
        self.model = model
        if normalization_scale is not None:
            normalization_scale = copy_scale(normalization_scale)
        self.register_buffer("normalization_scale", normalization_scale)
        self.loss = loss
        self.learning_rate = float(learning_rate)
        self._core_flags = tuple(p.requires_grad for p in model.core.parameters())
        self.model.core.requires_grad_(False)
        self.model.warp_only = True

    def forward(self, inputs):
        return self.model(inputs)

    def on_load_checkpoint(self, checkpoint):
        _restore_drift_optimizer(checkpoint, self.model, warp_only=True)

    def on_before_optimizer_step(self, optimizer):
        """Reject nonfinite warp gradients before an optimizer update."""
        _check_gradients(self.model.warp)

    def training_step(self, batch, batch_idx):
        if not self.model.warp_only:
            raise ValueError("transport pretraining requires warp_only=True")
        if not isinstance(batch, (tuple, list)) or len(batch) not in (2, 3):
            raise ValueError(
                "batch must contain context, targets and optional static_fields"
            )
        context, target = batch[:2]
        static_fields = batch[2] if len(batch) == 3 else None
        if self.normalization_scale is not None:
            context = normalize(context, self.normalization_scale)
            target = normalize(target, self.normalization_scale)
        result = rollout(self.model, context, 1, static_fields=static_fields)
        losses = rollout_loss(result, target, self.loss)
        total = losses.total
        batch_size = context.shape[0]
        self.log_dict(
            {
                "pretrain/loss": total,
                "pretrain/task": losses.task[0],
                "pretrain/velocity": losses.velocity[0],
            },
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        return total

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.warp.parameters(), lr=self.learning_rate)

    def joint_model(self):
        """Restore core trainability and return the model for joint training."""
        for parameter, requires_grad in zip(
            self.model.core.parameters(), self._core_flags
        ):
            parameter.requires_grad_(requires_grad)
        self.model.warp_only = False
        return self.model


def make_pretrainer(
    *,
    output_dir,
    accelerator,
    devices,
    strategy="auto",
    joint_epochs=500,
    pretrain_epochs=None,
):
    """Create a trainer for transport pretraining without gradient clipping.

    By default pretraining lasts one tenth of the joint epochs, at least one.
    Pass pretrain_epochs to select a different positive epoch count.
    """
    if not isinstance(joint_epochs, int) or isinstance(joint_epochs, bool):
        raise TypeError("joint_epochs must be an integer")
    if joint_epochs < 1:
        raise ValueError("joint_epochs must be positive")
    if pretrain_epochs is None:
        pretrain_epochs = max(1, joint_epochs // 10)
    if not isinstance(pretrain_epochs, int) or isinstance(pretrain_epochs, bool):
        raise TypeError("pretrain_epochs must be an integer")
    if pretrain_epochs < 1:
        raise ValueError("pretrain_epochs must be positive")
    return make_trainer(
        output_dir=output_dir,
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        max_epochs=pretrain_epochs,
        gradient_clip_val=0.0,
    )
