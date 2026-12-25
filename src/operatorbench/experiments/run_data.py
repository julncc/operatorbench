"""Load declared experiment data and replay its training-only normalization."""

import json
from pathlib import Path
import torch
from operatorbench.data.batches import make_loaders, make_trajectory_loaders
from operatorbench.data.case_data import load_source_case
from operatorbench.experiments.experiment_config import selected_case
from operatorbench.training.transport_pretraining import PretrainingData
from operatorbench.data.normalization import (
    copy_scale,
    fit_max_abs,
    fit_trajectory_max_abs,
)
from operatorbench.training.rollout_training import TrajectoryData
from operatorbench.experiments.runtime import _progress


def _load_case(settings, directory=None, *, expected=None):
    """Assemble a source case, replaying saved membership before worker reads."""
    spec = selected_case(settings)
    if directory is not None:
        with (Path(directory) / "data.json").open(encoding="utf-8") as file:
            saved = json.load(file)
        if expected is not None and saved != expected:
            raise ValueError("saved run data does not match the comparison membership")
        expected = saved
    if spec.source.kind == "generated":
        message = (
            f"Loading saved data from {spec.artifact_path}"
            if spec.artifact_path.exists()
            else f"Generating data at {spec.artifact_path} with {settings['data']['workers']} workers"
        )
    else:
        message = f"Indexing official Well membership at {spec.source.data_path}"
    _progress(settings, message, include_model=False)
    loaded = load_source_case(
        spec,
        settings["run"]["fold"],
        workers=settings["data"]["workers"],
        expected=expected,
        require_prepared=expected is not None,
    )
    _progress(
        settings,
        f"Data ready: train={loaded.role_count('train')}, "
        f"validation={loaded.role_count('val')}, test={loaded.role_count('test')} trajectories",
        include_model=False,
    )
    return loaded


def _normalization_provenance(case):
    """Bind scales to physical channel meaning and the full training declaration."""
    snapshot = case.snapshot
    return {
        "method": "max_abs",
        "case": case.name,
        "fold": case.fold,
        "source": snapshot["source"],
        "task": snapshot["task"],
        "layout": snapshot["layout"],
        "training": snapshot["membership"]["train"],
    }


def _fit_normalization(settings, case):
    """Fit once in the coordinator, using only the selected training role."""
    if settings["training"].get("normalization", "none") == "none":
        _progress(settings, "Normalization is disabled; using physical field values")
        return None
    if case.eager is not None:
        scale = fit_max_abs(case.eager.train.trajectories)
    else:
        scale = fit_trajectory_max_abs(
            case.train,
            membership=case.membership,
            layout=case.layout,
        )
    _progress(settings, f"Fitted training-only max-absolute scales: {scale.tolist()}")
    return {**_normalization_provenance(case), "scale": scale.tolist()}


def _normalization_scale(settings, directory, case):
    """Read saved scales without scanning or refitting source trajectories."""
    if settings["training"].get("normalization", "none") == "none":
        return None
    with (directory / "normalization.json").open(encoding="utf-8") as file:
        saved = json.load(file)
    expected = _normalization_provenance(case)
    if not isinstance(saved, dict) or set(saved) != set(expected) | {"scale"}:
        raise ValueError("invalid saved normalization statistics")
    if any(saved[key] != value for key, value in expected.items()):
        raise ValueError(
            "saved normalization does not match the selected training data"
        )
    if not isinstance(saved["scale"], list) or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in saved["scale"]
    ):
        raise ValueError("saved normalization scales must be numeric")
    scale = copy_scale(torch.tensor(saved["scale"], dtype=torch.float32, device="cpu"))
    if scale.numel() != case.layout.shape[-1]:
        raise ValueError("saved normalization scales must match the data channels")
    return scale


def _batch_options(settings):
    """Pass configured loading controls consistently to preflight and workers."""
    execution = settings["execution"]
    options = {
        "batch_size": settings["training"]["batch_size"],
        "rollout_steps": settings["training"].get("rollout_steps"),
        "window_stride": settings["training"].get("window_stride", 1),
        "workers": execution["workers"],
        "seed": settings["run"]["seed"],
    }
    for name in (
        "pin_memory",
        "persistent_workers",
        "prefetch_factor",
        "multiprocessing_context",
    ):
        options[name] = execution[name]
    return options


def _data_module(settings, case, *, pretraining):
    options = _batch_options(settings)
    if pretraining:
        if case.eager is None:
            raise ValueError(
                "Well pretraining requires a window reader and is not supported"
            )
        return PretrainingData(
            case.eager,
            **{name: options[name] for name in ("batch_size", "workers", "seed")},
        )
    return TrajectoryData(case, **options)


def _check_batches(settings, case):
    """Validate role separation and joint/pretraining per-rank coverage."""
    options = {
        **_batch_options(settings),
        "world_size": settings["execution"]["devices"],
        "rank": 0,
    }
    if case.eager is not None:
        make_loaders(case.eager, **options)
    else:
        make_trajectory_loaders(
            train=case.train,
            val=case.val,
            test=case.test,
            layout=case.layout,
            **options,
        )
    if settings["pretraining"]["enabled"]:
        if case.eager is None:
            raise ValueError(
                "Well pretraining requires a window reader and is not supported"
            )
        values = case.eager.train.trajectories
        windows = len(values) * (values.shape[1] - case.eager.history)
        world_size = options["world_size"]
        if windows % world_size:
            raise ValueError(
                f"pretraining has {windows} one-step windows, not divisible by "
                f"world_size {world_size}; choose a compatible split or device count"
            )
