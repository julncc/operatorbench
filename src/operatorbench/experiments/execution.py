"""Prepare, run and resume one configured model experiment."""

import json
from pathlib import Path
import tempfile
import lightning.pytorch as pl
from operatorbench.experiments.experiment_config import load_experiment
from operatorbench.experiments.experiment_files import (
    create_pretraining,
    create_run,
    save_result,
    set_status,
    verify_run,
)
from operatorbench.experiments.run_models import _architecture, _checkpoint, _model
from operatorbench.experiments.run_data import (
    _check_batches,
    _fit_normalization,
    _load_case,
    _normalization_scale,
)
from operatorbench.experiments.runtime import (
    _check_coordinator_environment,
    _check_devices,
    _check_run_directory,
    _launch,
    _preparation_lock,
    _progress,
    _run_dir,
    _run_lock,
    _status,
)
from operatorbench.experiments.inspection import _inspection_images, _loss_plot
from operatorbench.utils import check_output_tree
from operatorbench.visualization.run_plots import save_pretraining_plot


def _settings(path, case_index):
    return load_experiment(path, case_index=case_index)


def _pretrain(settings, directory, *, resume):
    directory = check_output_tree(directory)
    stage = check_output_tree(directory / "pretraining", root=directory)
    if not stage.exists():
        create_pretraining(directory)
    status = _status(stage)
    checkpoint = stage / "checkpoints" / "last.ckpt"
    if status == "completed":
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing pretraining checkpoint: {checkpoint}")
        _progress(settings, f"Using completed transport pretraining: {checkpoint}")
        return
    set_status(stage, "running")
    try:
        if not (stage / "result.json").exists():
            _progress(settings, "Starting transport pretraining")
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
        _progress(settings, f"Transport pretraining complete: {checkpoint}")
    except BaseException:
        set_status(stage, "failed")
        raise


def _execute(settings, directory, *, resume, inspection_count=None):
    directory = check_output_tree(directory)
    if settings["pretraining"]["enabled"]:
        _pretrain(settings, directory, resume=resume)
        _progress(settings, "Generating pretraining diagnostic plot")
        save_pretraining_plot(directory, settings["training"]["loss"])
    else:
        _progress(settings, "Transport pretraining is disabled")
    _progress(settings, "Starting joint training")
    _launch(directory, "fit", resume=resume)
    _progress(settings, "Joint training complete")
    _loss_plot(settings, directory)
    if inspection_count is not None:
        case = _load_case(settings, directory)
        _inspection_images(settings, case, directory, inspection_count)
        del case
    checkpoint = _checkpoint(settings, directory)
    _progress(settings, f"Starting test evaluation using {checkpoint}")
    with tempfile.TemporaryDirectory(
        prefix=".test-evaluation-", dir=directory
    ) as temporary:
        output = Path(temporary) / "metrics.json"
        _launch(directory, "test", output=output)
        with output.open(encoding="utf-8") as file:
            metrics = json.load(file)["metrics"]
    _progress(settings, "Test evaluation complete")
    return {"checkpoint": str(checkpoint.relative_to(directory)), "test": metrics}


def run_experiment(
    path,
    case_index,
    *,
    resume=False,
    source_revisions=None,
    inspection_count=None,
    data_snapshot=None,
):
    """Train and evaluate one zero-based case on a single node.

    Call once per case, for example from a SLURM job array. Lightning launches
    local workers for each stage. An existing run is rejected unless resume=True;
    resume verifies saved settings, source membership and statistics before continuing.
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
    _check_run_directory(settings, directory)
    with _preparation_lock(directory.parent.parent):
        if resume:
            verify_run(directory, settings)
        elif directory.exists() or directory.is_symlink():
            raise FileExistsError(f"run already exists: {directory}")
        case = _load_case(
            settings, directory if resume else None, expected=data_snapshot
        )
        _check_batches(settings, case)
        pl.seed_everything(settings["run"]["seed"], workers=True)
        model = _model(settings, case)
        if not resume:
            statistics = _fit_normalization(settings, case)
            directory = create_run(
                settings,
                architecture=_architecture(settings, model),
                data_snapshot=case.snapshot,
                normalization=statistics,
                source_revisions=source_revisions,
            )
            if statistics is not None:
                _progress(
                    settings,
                    f"Saved normalization statistics: {directory / 'normalization.json'}",
                )
        else:
            _normalization_scale(settings, directory, case)
        del case, model
    with _run_lock(directory):
        if resume:
            verify_run(directory, settings)
            if _status(directory) == "completed":
                _checkpoint(settings, directory)
                result_path = directory / "result.json"
                with result_path.open(encoding="utf-8") as file:
                    result = json.load(file)
                if not isinstance(result, dict) or not result:
                    raise ValueError("a completed run requires a nonempty result")
                _progress(settings, f"Using completed model run: {directory}")
                return directory
        set_status(directory, "running")
        try:
            result_path = directory / "result.json"
            if result_path.exists():
                _progress(settings, f"Using existing test result: {result_path}")
                with result_path.open(encoding="utf-8") as file:
                    result = json.load(file)
            else:
                result = _execute(
                    settings,
                    directory,
                    resume=resume,
                    inspection_count=inspection_count,
                )
                save_result(directory, result)
            set_status(directory, "completed")
            _progress(settings, f"Model run complete: {directory}")
        except BaseException:
            set_status(directory, "failed")
            raise
    return directory
