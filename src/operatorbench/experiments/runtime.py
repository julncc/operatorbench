"""Coordinate local processes, output paths, locks and contextual progress."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
from operatorbench.data.case_data import check_case_paths
from operatorbench.experiments.experiment_config import load_experiment, selected_case


def _run_dir(settings):
    return check_case_paths(selected_case(settings)) / "runs" / settings["run"]["name"]


def _comparison_directory(preparation, name):
    """Keep comparison artifacts below their declared output root."""
    root = Path(preparation).resolve() / "comparisons"
    output = root / name
    if root.is_symlink() or output.is_symlink():
        raise ValueError("comparison directories must not be symbolic links")
    return output


def _progress(settings, message, *, include_model=True):
    """Print a contextual progress message once per local worker group."""
    rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    if rank != "0":
        return
    context = []
    problem = settings.get("run", {}).get("case")
    fold = settings.get("run", {}).get("fold")
    model = settings.get("model", {}).get("model") if include_model else None
    if problem is not None:
        context.append(f"problem={problem}")
    if fold is not None:
        context.append(f"fold={fold}")
    if model is not None:
        context.append(f"model={model}")
    prefix = " ".join(context) or "operatorbench"
    print(f"[{prefix}] {message}", flush=True)


def _scale_progress(settings, action, scale):
    """Report a scaling operation once per stage when normalization is enabled."""
    if scale is not None:
        _progress(settings, f"{action} using per-channel scales {scale.tolist()}")


def _check_run_directory(settings, directory):
    """Require a saved run to be in its configured problem and run directory."""
    expected = Path(os.path.abspath(_run_dir(settings)))
    actual = Path(os.path.abspath(directory))
    if actual != expected:
        raise ValueError(
            f"run directory must match the saved configuration: {expected}"
        )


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
