"""Train LSNO's transport on every one-step training window."""

import math
from numbers import Real

import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from operatorbench.data.batches import _integer, validate_case_data
from operatorbench.training.losses import rollout_loss
from operatorbench.training.rollout import rollout
from operatorbench.models import LSNO
from operatorbench.data.normalization import copy_scale, normalize
from operatorbench.training.rollout_training import _check_gradients, make_trainer


class _TrainingWindows(Dataset):
    """Index one context and next frame without materializing all windows."""

    def __init__(self, trajectories, history):
        self.trajectories = trajectories
        self.history = history
        self.windows_per_trajectory = trajectories.shape[1] - history

    def __len__(self):
        return len(self.trajectories) * self.windows_per_trajectory

    def __getitem__(self, index):
        trajectory, start = divmod(index, self.windows_per_trajectory)
        values = self.trajectories[trajectory]
        end = start + self.history
        return values[start:end], values[end : end + 1]


class PretrainingData(pl.LightningDataModule):
    """Shuffle one-step windows made solely from saved training trajectories."""

    def __init__(self, case, *, batch_size, workers, seed):
        super().__init__()
        self.case = case
        self.batch_size = batch_size
        self.workers = workers
        self.seed = seed
        self.loader = None

    def setup(self, stage):
        _integer(self.batch_size, "batch_size", 1)
        _integer(self.workers, "workers", 0)
        _integer(self.seed, "seed", 0)
        validate_case_data(self.case)
        dataset = _TrainingWindows(self.case.train.trajectories, self.case.history)
        if len(dataset) % self.trainer.world_size:
            raise ValueError(
                f"training has {len(dataset)} windows, not divisible by world_size "
                f"{self.trainer.world_size}; choose a compatible split or device count"
            )
        sampler = DistributedSampler(
            dataset,
            num_replicas=self.trainer.world_size,
            rank=self.trainer.global_rank,
            shuffle=True,
            seed=self.seed,
            drop_last=False,
        )
        self.loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=self.workers,
            drop_last=False,
            generator=torch.Generator().manual_seed(self.seed),
        )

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
    training-fitted channel scales to both history and target. Adam has no
    weight decay or scheduler in this stage. Nonfinite gradients or gradient
    norms stop training before the optimizer can change the warp parameters.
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

    def on_before_optimizer_step(self, optimizer):
        """Reject nonfinite warp gradients before an optimizer update."""
        _check_gradients(self.model.warp)

    def training_step(self, batch, batch_idx):
        if not self.model.warp_only:
            raise ValueError("transport pretraining requires warp_only=True")
        context, target = batch
        if self.normalization_scale is not None:
            context = normalize(context, self.normalization_scale)
            target = normalize(target, self.normalization_scale)
        result = rollout(self.model, context, 1)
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
