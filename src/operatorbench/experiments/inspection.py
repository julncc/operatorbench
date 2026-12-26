"""Inspect saved checkpoints and coordinate their physical-unit figures."""

from contextlib import ExitStack
from copy import deepcopy
import os
from pathlib import Path
import torch
from operatorbench.experiments.experiment_config import load_experiment, selected_case
from operatorbench.experiments.experiment_files import _write_json, verify_run
from operatorbench.inference.prediction import predict_trajectory
from operatorbench.utils import checked_output_path, check_output_tree
from operatorbench.visualization import run_plots
from operatorbench.experiments.runtime import (
    _check_run_directory,
    _comparison_directory,
    _file_lock,
    _progress,
    _run_dir,
    _run_lock,
    _scale_progress,
    _status,
)
from operatorbench.experiments.run_models import _checkpoint, _prediction_model
from operatorbench.experiments.run_data import _load_case, _normalization_scale


def _loss_plot(settings, directory):
    """Save training and validation curves from the epoch logs."""
    _progress(settings, f"Generating loss plot: {directory / 'plots' / 'loss.png'}")
    run_plots.save_loss_plot(directory, settings["training"]["loss"])


def _inspection_images(settings, case, directory, count, *, device=None):
    """Save best-checkpoint predictions for the first train and validation records."""
    _check_run_directory(settings, directory)
    _progress(
        settings,
        f"Generating train and validation field plots and GIFs "
        f"({count} trajectories per role) in {directory / 'plots' / 'predictions'}",
    )
    checkpoint_path = _checkpoint(settings, directory)
    model, device = _prediction_model(
        settings, case, directory, device=device, checkpoint_path=checkpoint_path
    )
    scale = _normalization_scale(settings, directory, case)
    _scale_progress(settings, "Normalizing plot histories", scale)
    _scale_progress(settings, "Denormalizing plot predictions to physical units", scale)
    output = directory / "plots" / "predictions"
    records = {}
    for role_name in ("train", "val"):
        records[role_name] = []
        for index in range(count):
            trajectory, static_fields = case.trajectory(role_name, index)
            identity = case.identity(role_name, index)
            _progress(
                settings,
                f"Plotting {role_name} trajectory {index + 1}/{count}: "
                f"{identity['record_id']}",
            )
            prediction = predict_trajectory(
                model,
                device,
                trajectory,
                case.history,
                normalization_scale=scale,
                static_fields=static_fields,
            )
            reference = trajectory[case.history :].numpy()
            records[role_name].append(identity)
            run_plots.save_prediction_plots(
                reference,
                prediction,
                output / role_name,
                index=index,
                history=case.history,
                model_name=settings["model"]["model"],
                title=f"{case.name} · fold {case.fold} · {role_name} · {identity['record_id']}",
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
            "normalization": "normalization.json" if scale is not None else None,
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
    settings = load_experiment(directory / "config.json")
    _check_run_directory(settings, directory)
    with _run_lock(directory):
        _check_run_directory(settings, directory)
        verify_run(directory, settings)
        _checkpoint(settings, directory)
        case = _load_case(settings, directory)
        for role in ("train", "val"):
            available = case.role_count(role)
            if trajectories_per_role > available:
                raise ValueError(
                    f"{role} has {available} trajectories; cannot plot {trajectories_per_role}"
                )
        _loss_plot(settings, directory)
        _inspection_images(
            settings, case, directory, trajectories_per_role, device=device
        )
    return directory / "plots"


def _comparison_images(case, models, output, *, device=None):
    """Compare best checkpoints on one common test trajectory in a fold."""
    output = check_output_tree(output, root=case.path)
    print(
        f"[problem={case.name} fold={case.fold}] Generating multi-model "
        f"test comparison in {output}",
        flush=True,
    )
    trajectory, static_fields = case.trajectory("test", 0)
    reference = trajectory[case.history :].numpy()
    identity = case.identity("test", 0)
    predictions = {}
    checkpoints = {}
    normalizations = {}
    for name, (settings, directory) in models.items():
        checkpoint_path = _checkpoint(settings, directory)
        model, model_device = _prediction_model(
            settings, case, directory, device=device, checkpoint_path=checkpoint_path
        )
        scale = _normalization_scale(settings, directory, case)
        _scale_progress(settings, "Normalizing comparison histories", scale)
        _scale_progress(
            settings, "Denormalizing comparison predictions to physical units", scale
        )
        normalizations[name] = (
            str(directory / "normalization.json") if scale is not None else None
        )
        predictions[name] = predict_trajectory(
            model,
            model_device,
            trajectory,
            case.history,
            normalization_scale=scale,
            static_fields=static_fields,
        )
        checkpoints[name] = str(checkpoint_path)
        del model
        if model_device.type == "cuda":
            torch.cuda.empty_cache()
    if output.is_symlink():
        raise ValueError("comparison directory must not be a symbolic link")
    output.mkdir(parents=True, exist_ok=True)
    run_plots.save_comparison_plots(
        reference,
        predictions,
        output,
        history=case.history,
        title=f"{case.name} · fold {case.fold} · test · {identity['record_id']}",
    )
    _write_json(
        output / "comparison.json",
        {
            "fold": case.fold,
            "test_record": identity,
            "history": case.history,
            "checkpoints": checkpoints,
            "normalizations": normalizations,
        },
        replace=(output / "comparison.json").exists(),
    )


def plot_saved_comparisons(preparation, *, device="cpu"):
    """Compare completed saved models on the first test record of each fold."""
    preparation = checked_output_path(preparation, root=preparation)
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
            settings["run"]["fold"],
            selected_case(settings).task.history,
            selected_case(settings).task.frames,
        )
        groups.setdefault(key, []).append((settings, directory))
    if not groups:
        raise ValueError(f"no completed model runs found in {preparation / 'runs'}")

    output_root = _comparison_directory(preparation, "saved-models")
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
                        raise ValueError(
                            f"model run is no longer completed: {directory}"
                        )
                    verify_run(directory, settings)
                case = _load_case(runs[0][0], runs[0][1])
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
