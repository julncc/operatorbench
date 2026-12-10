"""Run configured problem cases with one local Lightning coordinator."""

import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import lightning.pytorch as pl
from lightning.fabric.plugins.environments import LightningEnvironment
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import DDPStrategy
import torch

from .batches import make_loaders
from .data import load_case
from .experiment_config import _MODELS, load_comparison, load_experiment
from .experiment_files import (
    _write_json,
    create_pretraining,
    create_run,
    save_result,
    set_status,
    verify_run,
)
from .pretraining import PretrainingData, TransportPretraining, make_pretrainer
from .losses import rollout
from .training import RolloutTraining, TrajectoryData, make_trainer
from .visualization.experiment_plots import plot_loss_curves, save_figure
from .visualization.rollout_plots import plot_rollout_comparison, save_rollout_gif


def _select_case(settings, case_index):
    """Record the selected zero-based case in resolved settings."""
    if not isinstance(case_index, int) or isinstance(case_index, bool):
        raise TypeError("case_index must be an integer")
    cases = settings["data"]["cases"]
    if case_index < 0 or case_index >= len(cases):
        raise ValueError(f"case_index must be between 0 and {len(cases) - 1}")
    settings["run"]["case"] = cases[case_index]["name"]
    return settings


def _settings(path, case_index):
    return _select_case(load_experiment(path), case_index)


def _run_dir(settings):
    name = settings["run"]["case"]
    case = next(case for case in settings["data"]["cases"] if case["name"] == name)
    return Path(case["path"]) / "runs" / settings["run"]["name"]


def _check_run_directory(settings, directory):
    """Require a saved run to be in its configured problem and run directory."""
    expected = Path(os.path.abspath(_run_dir(settings)))
    actual = Path(os.path.abspath(directory))
    if actual != expected:
        raise ValueError(f"run directory must match the saved configuration: {expected}")


def _local_checkpoint(directory, name, *, required, pretraining=False):
    """Select a checkpoint only from this stage's own checkpoints directory."""
    directory = Path(directory)
    stage = directory / "pretraining" if pretraining else directory
    expected = directory.resolve()
    if pretraining:
        expected = expected / "pretraining"
    expected = expected / "checkpoints"
    path = stage / "checkpoints" / name
    if not path.exists() and not path.is_symlink():
        if required:
            raise FileNotFoundError(f"missing checkpoint: {path}")
        return None
    if not path.is_file():
        raise ValueError(f"checkpoint is not a file: {path}")
    if path.resolve().parent != expected:
        raise ValueError(f"checkpoint must stay in its own stage directory: {path}")
    return path


def _load_case(settings):
    """Pass only the data sections to the existing Datum adapter."""
    with tempfile.TemporaryDirectory(prefix="operatorbench-data-") as directory:
        path = Path(directory) / "data.json"
        path.write_text(
            json.dumps({"data": settings["data"], "rollout": settings["rollout"]})
        )
        return load_case(path, settings["run"]["case"])


def _model(settings, case):
    """Build the configured model and check it fits the selected data."""
    spec = settings["model"]
    params = spec["parameters"]
    channels = case.train.trajectories.shape[-1]
    height, width = case.train.trajectories.shape[2:4]
    if spec["model"] == "fno":
        if params["out_channels"] != channels:
            raise ValueError("FNO output channels must match the data channels")
        if height % 2:
            raise ValueError("FNO requires an even data height")
    else:
        if params["channels_per_frame"] != channels:
            raise ValueError("model channels_per_frame must match the data channels")
        if (height, width) != (params["grid_size"], params["grid_size"]):
            raise ValueError("model grid_size must match the data grid")
    return _MODELS[spec["model"]](**params)


def _architecture(settings, model):
    """Describe the actual constructed model and its resolved settings."""
    return {
        "model": settings["model"]["model"],
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "parameters": settings["model"]["parameters"],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "modules": str(model),
    }


def _status(directory):
    with (directory / "run.json").open(encoding="utf-8") as file:
        return json.load(file)["status"]


@contextmanager
def _file_lock(path, *, blocking):
    """Coordinate processes through a lock on a shared filesystem."""
    with path.open("a+") as file:
        try:
            flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(file, flags)
        except BlockingIOError as error:
            raise RuntimeError("another coordinator is using this run") from error
        try:
            yield
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)


@contextmanager
def _run_lock(directory):
    """Keep multiple coordinators from updating a single run concurrently."""
    with _file_lock(directory / ".runner.lock", blocking=False):
        yield


@contextmanager
def _preparation_lock(preparation):
    """Serialize generation and validation of one shared preparation."""
    preparation.parent.mkdir(parents=True, exist_ok=True)
    lock = preparation.parent / f".{preparation.name}.datum.lock"
    with _file_lock(lock, blocking=True):
        yield


def _check_coordinator_environment():
    """Require one coordinator per case, with Lightning spawning local workers."""
    if any(name in os.environ for name in ("LOCAL_RANK", "RANK", "WORLD_SIZE")):
        raise ValueError(
            "launch one coordinator per case, not one per distributed rank"
        )


def _worker_environment(*, single_device):
    """Prepare local rendezvous without changing the coordinator environment."""
    environment = os.environ.copy()
    # Single-device auto cannot inject an explicit cluster environment here.
    # Avoid SLURM worker detection and rank-zero filtering for the local job.
    if single_device:
        environment.pop("SLURM_NTASKS", None)
        environment.pop("SLURM_PROCID", None)
    for name in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "NODE_RANK",
        "GROUP_RANK",
        "LOCAL_WORLD_SIZE",
    ):
        environment.pop(name, None)
    return environment


def _launch(directory, stage, *, resume=False, output=None):
    command = [
        sys.executable,
        "-m",
        "operatorbench.runner",
        "--worker",
        stage,
        "--run-dir",
        str(directory),
    ]
    if resume:
        command.append("--resume")
    if output is not None:
        command.extend(("--output", str(output)))
    settings = load_experiment(directory / "config.json")
    execution = settings["execution"]
    single_device = execution["devices"] == 1 and execution["strategy"] == "auto"
    subprocess.run(
        command, check=True, env=_worker_environment(single_device=single_device)
    )


def _logger(trainer, directory):
    trainer.loggers = [CSVLogger(save_dir=str(directory), name="metrics")]


def _best_callback(trainer, directory):
    """Save the final epoch and the smallest validation full-rollout error."""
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


def _check_devices(execution):
    """Reject unavailable explicitly requested GPUs before generating data."""
    if execution["accelerator"] != "gpu":
        return
    if not torch.cuda.is_available():
        raise ValueError("GPU acceleration was requested, but CUDA is unavailable")
    available = torch.cuda.device_count()
    if execution["devices"] > available:
        raise ValueError(
            f"requested {execution['devices']} GPUs, but only {available} are visible"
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


def _data_module(settings, case, *, pretraining):
    train, execution = settings["training"], settings["execution"]
    kind = PretrainingData if pretraining else TrajectoryData
    return kind(
        case,
        batch_size=train["batch_size"],
        workers=execution["workers"],
        seed=settings["run"]["seed"],
    )


def _check_batches(settings, case):
    """Validate role separation and per-rank coverage before starting workers."""
    make_loaders(
        case,
        batch_size=settings["training"]["batch_size"],
        workers=settings["execution"]["workers"],
        seed=settings["run"]["seed"],
        world_size=settings["execution"]["devices"],
        rank=0,
    )


def _pretraining_module(settings, model):
    return TransportPretraining(
        model,
        loss=settings["training"]["loss"],
        learning_rate=settings["pretraining"]["learning_rate"],
    )


def _joint_model(settings, model, directory):
    if not settings["pretraining"]["enabled"]:
        return model
    module = _pretraining_module(settings, model)
    path = _local_checkpoint(directory, "last.ckpt", required=True, pretraining=True)
    print(f"Loading transport pretraining checkpoint: {path}", flush=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    module.load_state_dict(checkpoint["state_dict"])
    return module.joint_model()


def _joint_module(settings, model):
    train = settings["training"]
    return RolloutTraining(
        model,
        loss=train["loss"],
        learning_rate=train["learning_rate"],
        weight_decay=train["weight_decay"],
        scheduler_step=train["scheduler_step"],
        scheduler_gamma=train["scheduler_gamma"],
        checkpoint_steps=train["checkpoint_steps"],
    )


def _pretrain_worker(settings, case, model, directory, resume):
    stage = directory / "pretraining"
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
    module = _pretraining_module(settings, model)
    checkpoint = (
        _local_checkpoint(directory, "last.ckpt", required=False, pretraining=True)
        if resume else None
    )
    checkpoint_path = str(checkpoint) if checkpoint is not None else None
    print(f"Transport pretraining resume checkpoint: {checkpoint_path}", flush=True)
    trainer.fit(
        module,
        datamodule=_data_module(settings, case, pretraining=True),
        ckpt_path=checkpoint_path,
    )


def _fit_worker(settings, case, model, directory, resume):
    model = _joint_model(settings, model, directory)
    trainer = _trainer(settings, directory)
    checkpoint = _local_checkpoint(directory, "last.ckpt", required=False) if resume else None
    checkpoint_path = str(checkpoint) if checkpoint is not None else None
    print(f"Joint-training resume checkpoint: {checkpoint_path}", flush=True)
    trainer.fit(
        _joint_module(settings, model),
        datamodule=_data_module(settings, case, pretraining=False),
        ckpt_path=checkpoint_path,
    )


def _checkpoint(settings, directory):
    checkpoint_dir = directory / "checkpoints"
    if settings["run"]["test_checkpoint"] == "last":
        return _local_checkpoint(directory, "last.ckpt", required=True)
    best = list(checkpoint_dir.glob("best-epoch=*.ckpt"))
    if len(best) != 1:
        raise ValueError(f"expected one best checkpoint, found {len(best)}")
    return _local_checkpoint(directory, best[0].name, required=True)


def _test_worker(settings, case, model, directory, output):
    trainer = _trainer(settings, directory)
    module = _joint_module(settings, model)
    metrics = trainer.test(
        module,
        datamodule=_data_module(settings, case, pretraining=False),
        ckpt_path=str(_checkpoint(settings, directory)),
    )
    if trainer.is_global_zero:
        _write_json(output, {"metrics": metrics[0]})


def _worker(stage, directory, *, resume=False, output=None):
    settings = load_experiment(directory / "config.json")
    _check_run_directory(settings, directory)
    verify_run(directory, settings)
    case = _load_case(settings)
    pl.seed_everything(settings["run"]["seed"], workers=True)
    model = _model(settings, case)
    if stage == "pretrain":
        _pretrain_worker(settings, case, model, directory, resume)
    elif stage == "fit":
        _fit_worker(settings, case, model, directory, resume)
    elif stage == "test":
        if output is None:
            raise ValueError("test worker requires an output path")
        _test_worker(settings, case, model, directory, output)
    else:
        raise ValueError(f"unknown worker stage: {stage}")


def _pretrain(settings, directory, *, resume):
    stage = directory / "pretraining"
    if not stage.exists():
        create_pretraining(directory)
    status = _status(stage)
    checkpoint = stage / "checkpoints" / "last.ckpt"
    if status == "completed":
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing pretraining checkpoint: {checkpoint}")
        return
    set_status(stage, "running")
    try:
        if not (stage / "result.json").exists():
            _launch(directory, "pretrain", resume=resume)
            if not checkpoint.is_file():
                raise FileNotFoundError(f"missing pretraining checkpoint: {checkpoint}")
            save_result(
                stage,
                {
                    "checkpoint": "checkpoints/last.ckpt",
                    "epochs": settings["pretraining"]["epochs"],
                },
            )
        elif not checkpoint.is_file():
            raise FileNotFoundError(f"missing pretraining checkpoint: {checkpoint}")
        set_status(stage, "completed")
    except BaseException:
        set_status(stage, "failed")
        raise


def _execute(settings, directory, *, resume, inspection_count=None):
    if settings["pretraining"]["enabled"]:
        _pretrain(settings, directory, resume=resume)
    _launch(directory, "fit", resume=resume)
    _loss_plot(settings, directory)
    if inspection_count is not None:
        case = _load_case(settings)
        _inspection_images(settings, case, directory, inspection_count)
        del case
    checkpoint = _checkpoint(settings, directory)
    with tempfile.TemporaryDirectory(prefix="operatorbench-test-") as temporary:
        output = Path(temporary) / "metrics.json"
        _launch(directory, "test", output=output)
        with output.open(encoding="utf-8") as file:
            metrics = json.load(file)["metrics"]
    return {"checkpoint": str(checkpoint.relative_to(directory)), "test": metrics}


def run_experiment(
    path, case_index, *, resume=False, source_revisions=None, inspection_count=None
):
    """Train and evaluate one zero-based case on a single node.

    Call once per case, for example from a SLURM job array. Lightning launches
    local workers for each stage. An existing run is rejected unless resume=True;
    resume verifies saved settings and preparation files before continuing.
    The caller must not resume while a different coordinator owns the run.
    """
    _check_coordinator_environment()
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean")
    if resume and source_revisions is not None:
        raise ValueError("source revisions cannot be changed when resuming")
    settings = _settings(path, case_index)
    _check_devices(settings["execution"])
    directory = _run_dir(settings)
    with _preparation_lock(directory.parent.parent):
        if resume:
            verify_run(directory, settings)
        elif directory.exists() or directory.is_symlink():
            raise FileExistsError(f"run already exists: {directory}")
        case = _load_case(settings)
        _check_batches(settings, case)
        pl.seed_everything(settings["run"]["seed"], workers=True)
        model = _model(settings, case)
        if not resume:
            directory = create_run(
                settings,
                architecture=_architecture(settings, model),
                source_revisions=source_revisions,
            )
        del case, model
    with _run_lock(directory):
        if resume:
            verify_run(directory, settings)
        set_status(directory, "running")
        try:
            result_path = directory / "result.json"
            if result_path.exists():
                with result_path.open(encoding="utf-8") as file:
                    result = json.load(file)
            else:
                result = _execute(
                    settings, directory, resume=resume, inspection_count=inspection_count
                )
                save_result(directory, result)
            set_status(directory, "completed")
        except BaseException:
            set_status(directory, "failed")
            raise
    return directory


def _comparison_case(settings, fold, count):
    """Load one saved fold and check that its roles can be trained and plotted."""
    settings = deepcopy(settings)
    settings["data"]["fold"] = fold
    preparation = _run_dir(settings).parent.parent
    with _preparation_lock(preparation):
        case = _load_case(settings)
        _check_batches(settings, case)
    for role in ("train", "val"):
        available = len(getattr(case, role).trajectories)
        if count > available:
            raise ValueError(
                f"fold {fold} {role} has {available} trajectories; "
                f"cannot plot {count}"
            )
    return case


def _comparison_model_settings(experiment, comparison, case, name):
    """Build and validate one model's settings for the selected fold."""
    settings = deepcopy(experiment)
    settings["data"]["fold"] = case.fold
    settings["run"]["name"] = f"{experiment['run']['name']}-{name}-fold-{case.fold}"
    settings["run"]["test_checkpoint"] = "best"
    channels = case.train.trajectories.shape[-1]
    height = case.train.trajectories.shape[2]
    history = case.history
    if name == "fno":
        parameters = {"in_channels": history * channels, "out_channels": channels}
    else:
        parameters = {
            "history": history,
            "channels_per_frame": channels,
            "grid_size": height,
        }
    for key, value in comparison["model_parameters"][name].items():
        if key in parameters and value is None:
            continue
        parameters[key] = value
    settings["model"] = {"model": name, "parameters": parameters}
    if name != "lsno":
        settings["pretraining"]["enabled"] = False

    with tempfile.TemporaryDirectory(prefix="operatorbench-model-") as temporary:
        path = Path(temporary) / "config.json"
        path.write_text(json.dumps(settings))
        resolved = load_experiment(path)
    model = _model(resolved, case)
    del model
    return resolved


def _same_comparison_plan(saved, current, case):
    """Check that a saved plan describes the same runs on this case."""
    if saved == current:
        return True
    if not isinstance(saved, dict) or set(saved) != {"experiment", "comparison"}:
        return False
    if not isinstance(saved["experiment"], dict):
        return False
    saved_experiment = deepcopy(saved["experiment"])
    current_experiment = deepcopy(current["experiment"])
    saved_experiment.pop("model", None)
    current_experiment.pop("model", None)
    if saved_experiment != current_experiment:
        return False
    previous = saved["comparison"]
    selected = current["comparison"]
    if not isinstance(previous, dict) or set(previous) != {
        "models", "folds", "trajectories_per_role", "model_parameters"
    }:
        return False
    for key in ("models", "folds", "trajectories_per_role"):
        if previous.get(key) != selected[key]:
            return False
    for name in selected["models"]:
        old = _comparison_model_settings(saved["experiment"], previous, case, name)
        new = _comparison_model_settings(current["experiment"], selected, case, name)
        if old != new:
            return False
    return True


def _comparison_run(
    settings, case_index, *, resume, source_revisions, inspection_count=None
):
    """Train one model or verify a completed run during an explicit resume."""
    directory = _run_dir(settings)
    if resume and directory.exists() and _status(directory) == "completed":
        verify_run(directory, settings)
        _checkpoint(settings, directory)
        if not (directory / "result.json").is_file():
            raise FileNotFoundError(
                f"missing completed run result: {directory / 'result.json'}"
            )
        return directory
    with tempfile.TemporaryDirectory(prefix="operatorbench-run-") as temporary:
        path = Path(temporary) / "config.json"
        path.write_text(json.dumps(settings))
        existing = directory.exists()
        return run_experiment(
            path,
            case_index,
            resume=resume and existing,
            source_revisions=None if existing else source_revisions,
            inspection_count=inspection_count,
        )


def _prediction_model(settings, case, directory, *, device=None, checkpoint_path=None):
    """Restore the validation-selected checkpoint for evaluation."""
    model = _model(settings, case)
    module = _joint_module(settings, model)
    if checkpoint_path is None:
        checkpoint_path = _checkpoint(settings, directory)
    else:
        expected = Path(directory) / "checkpoints" / Path(checkpoint_path).name
        if Path(checkpoint_path).absolute() != expected.absolute():
            raise ValueError(f"checkpoint must belong to the selected run: {checkpoint_path}")
        checkpoint_path = _local_checkpoint(directory, expected.name, required=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    module.load_state_dict(checkpoint["state_dict"])
    if device is None:
        device = (
            "cuda"
            if settings["execution"]["accelerator"] != "cpu"
            and torch.cuda.is_available()
            else "cpu"
        )
    device = torch.device(device)
    return module.model.to(device).eval(), device


def _predict_trajectory(model, device, trajectory, history):
    """Forecast a trajectory using only its initial history."""
    context = trajectory[:history].unsqueeze(0).to(device)
    with torch.inference_mode():
        predictions = rollout(model, context, len(trajectory) - history).predictions
    return predictions[0].cpu().numpy()


def _loss_series(directory):
    """Read epoch metrics, replacing interrupted epochs with resumed values."""
    metrics = ("train/task_per_step", "val/task_per_step", "val/relative_l2_full")
    series = {name: {} for name in metrics}
    files = sorted(
        (directory / "metrics").glob("version_*/metrics.csv"),
        key=lambda path: int(path.parent.name.removeprefix("version_")),
    )
    for path in files:
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        training_epochs = [
            int(row["epoch"]) for row in rows
            if row.get("epoch") and row.get("train/task_per_step")
        ]
        if not training_epochs:
            continue
        first_epoch = min(training_epochs)
        for values in series.values():
            for epoch in list(values):
                if epoch >= first_epoch:
                    del values[epoch]
        for row in rows:
            if not row.get("epoch"):
                continue
            epoch = int(row["epoch"])
            for name in metrics:
                if row.get(name):
                    value = float(row[name])
                    if not math.isfinite(value):
                        raise ValueError(f"nonfinite {name} in {path}")
                    series[name][epoch] = value
    if not series["train/task_per_step"] or not series["val/task_per_step"]:
        raise ValueError(f"training and validation metrics not found in {directory}")
    return series


def _loss_plot(settings, directory):
    """Save training and validation curves from the epoch logs."""
    series = _loss_series(directory)
    figure, _ = plot_loss_curves(series, settings["training"]["loss"])
    save_figure(figure, directory / "plots" / "loss.png")


def _identity(role, index):
    return {
        "index": index,
        "record_id": role.record_ids[index],
        "group_id": role.group_ids[index],
        "source_id": role.source_ids[index],
    }


def _inspection_images(settings, case, directory, count, *, device=None):
    """Save best-checkpoint predictions for the first train and validation records."""
    checkpoint_path = _checkpoint(settings, directory)
    model, device = _prediction_model(
        settings, case, directory, device=device, checkpoint_path=checkpoint_path
    )
    output = directory / "plots" / "predictions"
    records = {}
    for role_name in ("train", "val"):
        role = getattr(case, role_name)
        records[role_name] = []
        for index in range(count):
            trajectory = role.trajectories[index]
            prediction = _predict_trajectory(model, device, trajectory, case.history)
            reference = trajectory[case.history :].numpy()
            identity = _identity(role, index)
            records[role_name].append(identity)
            for channel in range(reference.shape[-1]):
                figure, _ = plot_rollout_comparison(
                    reference[..., channel],
                    {settings["model"]["model"]: prediction[..., channel]},
                    first_frame=case.history,
                    show_error=True,
                    title=f"{case.name} · fold {case.fold} · {role_name} · {identity['record_id']}",
                )
                path = (
                    output
                    / role_name
                    / f"trajectory-{index:03d}-channel-{channel:03d}.png"
                )
                save_figure(figure, path)
                save_rollout_gif(
                    reference[..., channel],
                    prediction[..., channel],
                    path.with_suffix(".gif"),
                    first_frame=case.history,
                    model_name=settings["model"]["model"].upper(),
                )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    output.mkdir(parents=True, exist_ok=True)
    _write_json(
        output / "inspection.json",
        {
            "fold": case.fold,
            "checkpoint": str(checkpoint_path.relative_to(directory)),
            "history": case.history,
            "records": records,
        },
        replace=(output / "inspection.json").exists(),
    )


def plot_saved_run(directory, *, trajectories_per_role=5, device="cpu"):
    """Regenerate a saved run's loss and train/validation prediction figures."""
    directory = Path(os.path.abspath(directory))
    if (
        not isinstance(trajectories_per_role, int)
        or isinstance(trajectories_per_role, bool)
        or trajectories_per_role < 1
    ):
        raise ValueError("trajectories_per_role must be a positive integer")
    if device not in ("cpu", "cuda"):
        raise ValueError("plot device must be cpu or cuda")
    with _run_lock(directory):
        settings = load_experiment(directory / "config.json")
        _check_run_directory(settings, directory)
        verify_run(directory, settings)
        _checkpoint(settings, directory)
        case = _load_case(settings)
        for role in ("train", "val"):
            available = len(getattr(case, role).trajectories)
            if trajectories_per_role > available:
                raise ValueError(
                    f"{role} has {available} trajectories; cannot plot {trajectories_per_role}"
                )
        _loss_plot(settings, directory)
        _inspection_images(settings, case, directory, trajectories_per_role, device=device)
    return directory / "plots"


def _comparison_images(case, models, output, *, device=None):
    """Compare best checkpoints on one common test trajectory in a fold."""
    role = case.test
    trajectory = role.trajectories[0]
    reference = trajectory[case.history :].numpy()
    identity = _identity(role, 0)
    predictions = {}
    checkpoints = {}
    for name, (settings, directory) in models.items():
        checkpoint_path = _checkpoint(settings, directory)
        model, model_device = _prediction_model(
            settings, case, directory, device=device, checkpoint_path=checkpoint_path
        )
        predictions[name] = _predict_trajectory(
            model, model_device, trajectory, case.history
        )
        checkpoints[name] = str(checkpoint_path)
        del model
        if model_device.type == "cuda":
            torch.cuda.empty_cache()
    output.mkdir(parents=True, exist_ok=True)
    for channel in range(reference.shape[-1]):
        fields = {name: value[..., channel] for name, value in predictions.items()}
        figure, _ = plot_rollout_comparison(
            reference[..., channel],
            fields,
            first_frame=case.history,
            show_error=True,
            title=f"{case.name} · fold {case.fold} · test · {identity['record_id']}",
        )
        save_figure(figure, output / f"channel-{channel:03d}.png")
    _write_json(
        output / "comparison.json",
        {
            "fold": case.fold,
            "test_record": identity,
            "history": case.history,
            "checkpoints": checkpoints,
        },
        replace=(output / "comparison.json").exists(),
    )


def plot_saved_comparisons(preparation, *, device="cpu"):
    """Compare completed saved models on the first test record of each fold."""
    preparation = Path(preparation).resolve()
    if device not in ("cpu", "cuda"):
        raise ValueError("plot device must be cpu or cuda")
    groups = {}
    for directory in sorted((preparation / "runs").iterdir()):
        if not directory.is_dir() or not (directory / "run.json").is_file():
            continue
        if _status(directory) != "completed":
            continue
        settings = load_experiment(directory / "config.json")
        if _run_dir(settings).parent.parent.resolve() != preparation:
            raise ValueError(f"run data path does not match {preparation}: {directory}")
        _check_run_directory(settings, directory)
        key = (
            settings["data"]["fold"],
            settings["rollout"]["history"],
            settings["rollout"]["frames"],
        )
        groups.setdefault(key, []).append((settings, directory))
    if not groups:
        raise ValueError(f"no completed model runs found in {preparation / 'runs'}")

    output_root = preparation / "comparisons" / "saved-models"
    output_root.mkdir(parents=True, exist_ok=True)
    outputs = []
    order = {"lsno": 0, "sno": 1, "fno": 2}
    with _file_lock(output_root / ".comparison.lock", blocking=False):
        for (fold, history, frames), runs in sorted(groups.items()):
            runs.sort(key=lambda item: (order[item[0]["model"]["model"]], item[1].name))
            with ExitStack() as locks:
                for settings, directory in runs:
                    locks.enter_context(_run_lock(directory))
                    if _status(directory) != "completed":
                        raise ValueError(f"model run is no longer completed: {directory}")
                    verify_run(directory, settings)
                case = _load_case(runs[0][0])
                models = {}
                for settings, directory in runs:
                    selected = deepcopy(settings)
                    selected["run"]["test_checkpoint"] = "best"
                    _checkpoint(selected, directory)
                    models[directory.name] = (selected, directory)
                output = output_root / f"fold-{fold}-history-{history}-frames-{frames}"
                _comparison_images(case, models, output, device=device)
                outputs.append(output)
    return outputs


def run_comparison(path, case_index, *, resume=False, source_revisions=None):
    """Train configured models and compare their best checkpoints for one case.

    Each fold uses its saved train, validation and test memberships. The first
    configured number of train and validation records are plotted per model.
    After all models in a fold finish, their best validation checkpoints are
    compared on the first test record before the next fold starts. A resume
    verifies the saved comparison plan and completed runs before reuse.
    """
    _check_coordinator_environment()
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean")
    if resume and source_revisions is not None:
        raise ValueError("source revisions cannot be changed when resuming")
    plan = load_comparison(path)
    experiment = _select_case(plan["experiment"], case_index)
    comparison = plan["comparison"]
    _check_devices(experiment["execution"])
    count = comparison["trajectories_per_role"]
    first_case = _comparison_case(experiment, comparison["folds"][0], count)
    for name in comparison["models"]:
        _comparison_model_settings(experiment, comparison, first_case, name)
    preparation = first_case.path
    output = preparation / "comparisons" / experiment["run"]["name"]
    if resume and not output.is_dir():
        raise FileNotFoundError(f"comparison does not exist: {output}")
    if not resume:
        output.mkdir(parents=True)
    with _file_lock(output / ".comparison.lock", blocking=False):
        plan_path = output / "plan.json"
        if resume:
            with plan_path.open(encoding="utf-8") as file:
                saved = json.load(file)
            if not _same_comparison_plan(saved["configuration"], plan, first_case):
                raise ValueError("comparison settings do not match the saved plan")
            source_revisions = saved["source_revisions"]
        else:
            _write_json(
                plan_path, {"configuration": plan, "source_revisions": source_revisions}
            )
        del first_case
        for fold in comparison["folds"]:
            case = _comparison_case(experiment, fold, count)
            settings_by_model = {
                name: _comparison_model_settings(experiment, comparison, case, name)
                for name in comparison["models"]
            }
            del case
            models = {}
            for name, settings in settings_by_model.items():
                print(f"Fold {fold}: preparing {name.upper()}", flush=True)
                directory = _comparison_run(
                    settings,
                    case_index,
                    resume=resume,
                    source_revisions=source_revisions,
                    inspection_count=count,
                )
                if not (directory / "plots" / "loss.png").is_file():
                    _loss_plot(settings, directory)
                case = _comparison_case(experiment, fold, count)
                inspection = directory / "plots" / "predictions" / "inspection.json"
                if resume or not inspection.is_file():
                    _inspection_images(settings, case, directory, count)
                del case
                models[name] = (settings, directory)
            case = _comparison_case(experiment, fold, count)
            print(f"Fold {fold}: comparing best validation checkpoints", flush=True)
            _comparison_images(case, models, output / f"fold-{fold}")
            del case
    return output


def _comparison_directories(plan):
    """Return each case's comparison directory in configuration order."""
    experiment = plan["experiment"]
    name = experiment["run"]["name"]
    return [
        Path(case["path"]) / "comparisons" / name
        for case in experiment["data"]["cases"]
    ]


def _resume_revisions(directories):
    """Read and check revisions shared by already-started comparisons."""
    saved_revisions = []
    for directory in directories:
        if directory.exists() or directory.is_symlink():
            with (directory / "plan.json").open(encoding="utf-8") as file:
                saved_revisions.append(json.load(file)["source_revisions"])
    if not saved_revisions:
        raise FileNotFoundError("no existing comparisons to resume")
    if any(revisions != saved_revisions[0] for revisions in saved_revisions[1:]):
        raise ValueError("existing comparisons have different source revisions")
    return saved_revisions[0]


def run_all_comparisons(path, *, resume=False, source_revisions=None):
    """Run each configured problem in order, including all its selected folds.

    On resume, existing comparisons are verified and later, unstarted cases
    are created with the original source revisions.
    """
    _check_coordinator_environment()
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean")
    if resume and source_revisions is not None:
        raise ValueError("source revisions cannot be changed when resuming")
    plan = load_comparison(path)
    _check_devices(plan["experiment"]["execution"])
    directories = _comparison_directories(plan)
    if resume:
        source_revisions = _resume_revisions(directories)
    else:
        for directory in directories:
            if directory.exists() or directory.is_symlink():
                raise FileExistsError(f"comparison already exists: {directory}")
    outputs = []
    for index, (case, directory) in enumerate(
        zip(plan["experiment"]["data"]["cases"], directories)
    ):
        if load_comparison(path) != plan:
            raise ValueError("comparison configuration changed during the run")
        existing = resume and (directory.exists() or directory.is_symlink())
        print(f"Case {index}: {case['name']}", flush=True)
        outputs.append(
            run_comparison(
                path, index, resume=existing,
                source_revisions=None if existing else source_revisions,
            )
        )
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", help="unified experiment JSON")
    parser.add_argument("case_index", nargs="?", type=int, help="zero-based case index")
    parser.add_argument("--resume", action="store_true", help="resume an existing run")
    parser.add_argument(
        "--plot-run", type=Path, help="regenerate plots for one saved model run"
    )
    parser.add_argument(
        "--plot-comparison", type=Path, help="compare saved model runs for one problem"
    )
    parser.add_argument("--trajectories-per-role", type=int, default=5)
    parser.add_argument("--plot-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--datum-revision", help="record the Datum source revision")
    parser.add_argument(
        "--operatorbench-revision", help="record the operatorbench source revision"
    )
    parser.add_argument(
        "--worker", choices=("pretrain", "fit", "test"), help=argparse.SUPPRESS
    )
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.plot_run or args.plot_comparison:
        if (
            (args.plot_run and args.plot_comparison)
            or args.worker
            or args.config
            or args.case_index is not None
            or args.resume
        ):
            parser.error("plot commands cannot be combined with training arguments")
        if args.plot_run:
            print(
                plot_saved_run(
                    args.plot_run,
                    trajectories_per_role=args.trajectories_per_role,
                    device=args.plot_device,
                )
            )
        else:
            for output in plot_saved_comparisons(
                args.plot_comparison, device=args.plot_device
            ):
                print(output)
    elif args.worker:
        if args.run_dir is None:
            parser.error("worker requires --run-dir")
        _worker(args.worker, args.run_dir, resume=args.resume, output=args.output)
    else:
        if args.config is None:
            parser.error("config is required")
        revisions = None
        if args.datum_revision is not None or args.operatorbench_revision is not None:
            revisions = {
                "datum": args.datum_revision,
                "operatorbench": args.operatorbench_revision,
            }
        if args.case_index is None:
            outputs = run_all_comparisons(
                args.config, resume=args.resume, source_revisions=revisions
            )
            for output in outputs:
                print(output)
        else:
            print(
                run_comparison(
                    args.config,
                    args.case_index,
                    resume=args.resume,
                    source_revisions=revisions,
                )
            )


if __name__ == "__main__":
    main()
