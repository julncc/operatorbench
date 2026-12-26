"""Execute one Lightning training, pretraining or test worker stage."""

import lightning.pytorch as pl
from lightning.fabric.plugins.environments import LightningEnvironment
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import DDPStrategy
from operatorbench.experiments.experiment_config import load_experiment
from operatorbench.experiments.experiment_files import _write_json, verify_run
from operatorbench.training.transport_pretraining import make_pretrainer
from operatorbench.training.rollout_training import make_trainer
from operatorbench.experiments.run_models import (
    _check_checkpoint_normalization,
    _checkpoint,
    _joint_model,
    _joint_module,
    _local_checkpoint,
    _model,
    _pretraining_module,
)
from operatorbench.experiments.runtime import (
    _check_run_directory,
    _output_roots,
    _progress,
    _scale_progress,
)
from operatorbench.utils import checked_output_path, check_output_tree
from operatorbench.experiments.run_data import (
    _data_module,
    _load_case,
    _normalization_scale,
)


def _logger(trainer, directory):
    directory = check_output_tree(directory)
    check_output_tree(directory / "metrics", root=directory)
    trainer.loggers = [CSVLogger(save_dir=str(directory), name="metrics")]


def _best_callback(trainer, directory):
    """Save the final epoch and the smallest validation full-rollout error."""
    directory = check_output_tree(directory)
    check_output_tree(directory / "checkpoints", root=directory)
    trainer.callbacks = [
        callback
        for callback in trainer.callbacks
        if not isinstance(callback, ModelCheckpoint)
    ]
    trainer.callbacks.append(
        ModelCheckpoint(
            dirpath=directory / "checkpoints",
            filename="best-epoch={epoch:03d}",
            auto_insert_metric_name=False,
            monitor="val/relative_l2_full",
            mode="min",
            save_top_k=1,
            save_last=True,
            every_n_epochs=1,
        )
    )


def _strategy(execution):
    """Let Lightning launch the local DDP workers despite inherited SLURM data."""
    strategy = execution["strategy"]
    if execution["devices"] == 1 and strategy == "auto":
        return "auto"
    start_method = "fork" if strategy == "ddp_fork" else "popen"
    return DDPStrategy(
        cluster_environment=LightningEnvironment(),
        find_unused_parameters=False,
        start_method=start_method,
    )


def _trainer(settings, directory):
    train, execution = settings["training"], settings["execution"]
    trainer = make_trainer(
        output_dir=directory,
        accelerator=execution["accelerator"],
        devices=execution["devices"],
        strategy=_strategy(execution),
        max_epochs=train["epochs"],
        gradient_clip_val=train["gradient_clip_val"],
    )
    _logger(trainer, directory)
    _best_callback(trainer, directory)
    return trainer


def _pretrain_worker(
    settings, case, model, directory, resume, normalization_scale=None
):
    directory = check_output_tree(directory)
    stage = check_output_tree(directory / "pretraining", root=directory)
    execution = settings["execution"]
    trainer = make_pretrainer(
        output_dir=stage,
        accelerator=execution["accelerator"],
        devices=execution["devices"],
        strategy=_strategy(execution),
        joint_epochs=settings["training"]["epochs"],
        pretrain_epochs=settings["pretraining"]["epochs"],
    )
    _logger(trainer, stage)
    module = _pretraining_module(settings, model, normalization_scale)
    checkpoint = (
        _local_checkpoint(directory, "last.ckpt", required=False, pretraining=True)
        if resume
        else None
    )
    checkpoint_path = str(checkpoint) if checkpoint is not None else None
    if checkpoint is not None:
        _check_checkpoint_normalization(checkpoint, normalization_scale)
    if checkpoint_path is not None:
        _progress(settings, f"Resuming transport pretraining from {checkpoint_path}")
    elif resume:
        _progress(
            settings,
            "No pretraining checkpoint in this run; starting pretraining from scratch",
        )
    else:
        _progress(
            settings,
            "Fresh pretraining: no checkpoint will be loaded; starting from scratch",
        )
    trainer.fit(
        module,
        datamodule=_data_module(settings, case, pretraining=True),
        ckpt_path=checkpoint_path,
    )


def _fit_worker(settings, case, model, directory, resume, normalization_scale=None):
    model = _joint_model(settings, model, directory, normalization_scale)
    trainer = _trainer(settings, directory)
    checkpoint = (
        _local_checkpoint(directory, "last.ckpt", required=False) if resume else None
    )
    checkpoint_path = str(checkpoint) if checkpoint is not None else None
    if checkpoint is not None:
        _check_checkpoint_normalization(checkpoint, normalization_scale)
    if checkpoint_path is not None:
        _progress(settings, f"Resuming training from checkpoint: {checkpoint_path}")
        if settings["pretraining"]["enabled"]:
            _progress(
                settings,
                "The joint checkpoint restores the model and replaces its pretrained initialization",
            )
    else:
        checkpoint_message = (
            "No joint-training checkpoint in this run"
            if resume
            else "Fresh training: no joint-training checkpoint will be loaded"
        )
        initialization = (
            "starting with pretrained transport weights"
            if settings["pretraining"]["enabled"]
            else "starting from scratch"
        )
        _progress(settings, f"{checkpoint_message}; {initialization}")
    trainer.fit(
        _joint_module(settings, model, normalization_scale),
        datamodule=_data_module(settings, case, pretraining=False),
        ckpt_path=checkpoint_path,
    )


def _test_worker(settings, case, model, directory, output, normalization_scale=None):
    trainer = _trainer(settings, directory)
    module = _joint_module(settings, model, normalization_scale)
    checkpoint = _checkpoint(settings, directory)
    _check_checkpoint_normalization(checkpoint, normalization_scale)
    _progress(settings, f"Loading checkpoint for test evaluation: {checkpoint}")
    metrics = trainer.test(
        module,
        datamodule=_data_module(settings, case, pretraining=False),
        ckpt_path=str(checkpoint),
    )
    if trainer.is_global_zero:
        _write_json(output, {"metrics": metrics[0]})


def _worker(stage, directory, *, resume=False, output=None):
    settings = load_experiment(directory / "config.json")
    _check_run_directory(settings, directory)
    if stage == "test":
        if output is None:
            raise ValueError("test worker requires an output path")
        artifact, forbidden = _output_roots(settings)
        output = checked_output_path(output, root=artifact, forbidden=forbidden)
    verify_run(directory, settings)
    case = _load_case(settings, directory)
    scale = _normalization_scale(settings, directory, case)
    pl.seed_everything(settings["run"]["seed"], workers=True)
    model = _model(settings, case)
    if stage == "pretrain":
        _scale_progress(
            settings, "Normalizing pretraining histories and targets", scale
        )
        _pretrain_worker(settings, case, model, directory, resume, scale)
    elif stage == "fit":
        _scale_progress(
            settings, "Normalizing training and validation histories and targets", scale
        )
        _scale_progress(
            settings,
            "Denormalizing validation predictions for physical-unit relative L2",
            scale,
        )
        _fit_worker(settings, case, model, directory, resume, scale)
    elif stage == "test":
        _scale_progress(settings, "Normalizing test histories and targets", scale)
        _scale_progress(
            settings,
            "Denormalizing test predictions for physical-unit relative L2",
            scale,
        )
        _test_worker(settings, case, model, directory, output, scale)
    else:
        raise ValueError(f"unknown worker stage: {stage}")
