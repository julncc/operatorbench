"""Lightning training for autoregressive trajectory windows."""

import math
from numbers import Real
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch
from torch import nn

from operatorbench.data.batches import make_loaders, make_trajectory_loaders
from operatorbench.data.case_data import SourceCase
from operatorbench.training.losses import rollout_loss
from operatorbench.training.rollout import Rollout, rollout
from operatorbench.training.metrics import relative_l2_full
from operatorbench.data.normalization import copy_scale, denormalize, normalize
from operatorbench.layers.stream_warp import StreamWarp
from operatorbench.utils import check_output_tree


def _restore_drift_optimizer(checkpoint, model, *, warp_only):
    """Keep legacy Adam moments attached to their original model parameters."""
    warp = getattr(model, "warp", None)
    optimizers = checkpoint.get("optimizer_states")
    if not isinstance(warp, StreamWarp) or not optimizers:
        return
    state = checkpoint["state_dict"]
    metadata = getattr(state, "_metadata", {}).get("model.warp", {})
    if not warp._is_legacy_state(state, "model.warp.", metadata):
        return

    # Both native training stages construct one Adam group in module order.
    # Joint training places the warp before the core. Insert the new IDs there
    # so that loading by position preserves every existing core moment.
    if len(optimizers) != 1 or len(optimizers[0]["param_groups"]) != 1:
        raise ValueError("expected one Adam parameter group in the legacy LSNO checkpoint")
    group = optimizers[0]["param_groups"][0]
    ids = list(group["params"])
    ordered = list((warp if warp_only else model).parameters())
    drift = set(warp.drift.parameters())
    if len(ids) + len(drift) != len(ordered):
        raise ValueError("legacy Adam parameter count does not match the LSNO model")
    for index, parameter in enumerate(ordered):
        if parameter in drift:
            ids.insert(index, max(ids) + 1)
    group["params"] = ids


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
    """Batch eager or on-demand source roles for each Lightning process.

    A SourceCase supplies either an eager CaseData or three lazy trajectory
    datasets with an explicit layout. Existing eager CaseData inputs remain
    supported. Execution controls are forwarded to the common batch builders;
    setup does not read lazy records or choose membership. ``rollout_steps``
    selects the training forecast length and ``window_stride`` its start stride.
    With no forecast length, each trajectory supplies one full-prefix rollout.
    Validation and test retain their complete declared forecast interval.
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
        rollout_steps=None,
        window_stride=1,
    ):
        super().__init__()
        self.case = case
        self.batch_size = batch_size
        self.workers = workers
        self.seed = seed
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor
        self.multiprocessing_context = multiprocessing_context
        self.rollout_steps = rollout_steps
        self.window_stride = window_stride
        self.loaders = None

    def setup(self, stage):
        options = {
            "batch_size": self.batch_size,
            "workers": self.workers,
            "seed": self.seed,
            "world_size": self.trainer.world_size,
            "rank": self.trainer.global_rank,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers,
            "prefetch_factor": self.prefetch_factor,
            "multiprocessing_context": self.multiprocessing_context,
            "rollout_steps": self.rollout_steps,
            "window_stride": self.window_stride,
        }
        if isinstance(self.case, SourceCase):
            if self.case.eager is None:
                self.loaders = make_trajectory_loaders(
                    train=self.case.train,
                    val=self.case.val,
                    test=self.case.test,
                    layout=self.case.layout,
                    **options,
                )
                return
            case = self.case.eager
        else:
            case = self.case
        self.loaders = make_loaders(case, **options)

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
    Batches contain history and targets, optionally followed by static spatial
    fields. Static fields condition every forecast step without normalization.
    Uneven distributed evaluation batches wrap these tensors in a data/valid
    mapping. All assignments execute forecasts, while only valid trajectories
    enter metric sums and counts, including when a rank receives only padding.
    Evaluation reduces float64 sums and counts once per epoch, then publishes
    their global means before validation-based checkpoint selection.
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
        self._evaluation_totals = None

    def forward(self, inputs):
        return self.model(inputs)

    def on_load_checkpoint(self, checkpoint):
        _restore_drift_optimizer(checkpoint, self.model, warp_only=False)

    def on_before_optimizer_step(self, optimizer):
        """Check gradients after distributed reduction and before clipping."""
        _check_gradients(self.model)

    def _normalize_batch(self, batch):
        """Scale dynamic histories and targets while preserving conditioning."""
        if not isinstance(batch, (tuple, list)) or len(batch) not in (2, 3):
            raise ValueError(
                "batch must contain context, targets and optional static_fields"
            )
        context, targets = batch[:2]
        static_fields = batch[2] if len(batch) == 3 else None
        if self.normalization_scale is None:
            return context, targets, static_fields
        return (
            normalize(context, self.normalization_scale),
            normalize(targets, self.normalization_scale),
            static_fields,
        )

    def training_step(self, batch, batch_idx):
        context, targets, static_fields = self._normalize_batch(batch)
        result = rollout(
            self.model,
            context,
            targets.shape[1],
            checkpoint_steps=self.checkpoint_steps,
            static_fields=static_fields,
        )
        losses = rollout_loss(
            result, targets, self.loss, alignment_weight=self.alignment_weight
        )
        total = losses.total
        batch_size = context.shape[0]
        self.log_dict(
            {
                "train/loss": total,
                "train/task_per_step": losses.task.mean(),
                "train/alignment_per_step": losses.alignment.mean(),
                "train/velocity_per_step": losses.velocity.mean(),
            },
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        return total

    def _evaluate(self, batch, role):
        valid = None
        if isinstance(batch, dict):
            if set(batch) != {"data", "valid"}:
                raise ValueError("evaluation mapping must contain data and valid")
            valid = batch["valid"]
            if not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool:
                raise TypeError("evaluation valid must be a boolean tensor")
            batch = batch["data"]
        context, targets, static_fields = self._normalize_batch(batch)
        count = context.shape[0]
        if valid is not None:
            if valid.shape != (count,):
                raise ValueError(
                    "evaluation valid must contain one entry per trajectory"
                )
            if valid.device != context.device:
                raise ValueError("evaluation valid must have the context device")
            count = int(valid.sum().item())
        physical_targets = batch[1]
        result = rollout(
            self.model, context, targets.shape[1], static_fields=static_fields
        )
        if count:
            if valid is not None and count < context.shape[0]:
                result = Rollout(
                    result.predictions[valid],
                    None if result.aligned is None else result.aligned[valid],
                    result.velocity,
                )
                targets = targets[valid]
                physical_targets = physical_targets[valid]
            task = rollout_loss(result, targets, self.loss).task.mean()
            predictions = result.predictions
            if self.normalization_scale is not None:
                predictions = denormalize(predictions, self.normalization_scale)
            error = relative_l2_full(predictions, physical_targets)
        else:
            task = targets.new_zeros(())
            error = targets.new_zeros(())
        if self._evaluation_totals is None:
            self._reset_evaluation()
        contribution = torch.stack((task.detach().double(), error.detach().double()))
        self._evaluation_totals[:2] += contribution * count
        self._evaluation_totals[2] += count

    def _reset_evaluation(self):
        """Allocate rank-local error sums and count outside DDP model buffers."""
        self._evaluation_totals = torch.zeros(
            3, dtype=torch.float64, device=self.device
        )

    def _finish_evaluation(self, role):
        """Reduce floating-point sums and count once before reporting epoch means."""
        totals = self._evaluation_totals
        if totals is None:
            return
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
        if totals[2] <= 0:
            raise ValueError(
                f"{role} evaluation requires at least one valid trajectory"
            )
        self.log_dict(
            {
                f"{role}/task_per_step": totals[0] / totals[2],
                f"{role}/relative_l2_full": totals[1] / totals[2],
            },
            on_step=False,
            on_epoch=True,
            batch_size=1,
            sync_dist=False,
        )
        self._evaluation_totals = None

    def on_validation_epoch_start(self):
        self._reset_evaluation()

    def on_validation_epoch_end(self):
        self._finish_evaluation("val")

    def on_test_epoch_start(self):
        self._reset_evaluation()

    def on_test_epoch_end(self):
        self._finish_evaluation("test")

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
    output_dir = check_output_tree(Path(output_dir))
    check_output_tree(output_dir / "logs", root=output_dir)
    check_output_tree(output_dir / "checkpoints", root=output_dir)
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
