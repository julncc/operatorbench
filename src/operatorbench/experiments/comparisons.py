"""Schedule configured cases, folds and models with authoritative saved plans."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from operatorbench.data.case_data import check_case_paths
from operatorbench.experiments.experiment_config import (
    _experiment,
    load_comparison,
    load_experiment,
    selected_case,
)
from operatorbench.experiments.experiment_files import _write_json, verify_run
from operatorbench.experiments.run_data import _check_batches, _load_case
from operatorbench.experiments.runtime import (
    _check_coordinator_environment,
    _check_devices,
    _comparison_directory,
    _file_lock,
    _preparation_lock,
    _progress,
    _run_dir,
    _status,
)
from operatorbench.experiments.run_models import _checkpoint, _model
from operatorbench.experiments.inspection import (
    _comparison_images,
    _inspection_images,
    _loss_plot,
)
from operatorbench.experiments.execution import run_experiment
from operatorbench.utils import check_output_tree


def _comparison_case(settings, fold, count, *, expected=None):
    """Load one saved fold and check that its roles can be trained and plotted."""
    settings = deepcopy(settings)
    settings["run"]["fold"] = fold
    preparation = _run_dir(settings).parent.parent
    with _preparation_lock(preparation):
        case = _load_case(settings, expected=expected)
        _check_batches(settings, case)
    for role in ("train", "val"):
        available = case.role_count(role)
        if count > available:
            raise ValueError(
                f"fold {fold} {role} has {available} trajectories; "
                f"cannot plot {count}"
            )
    return case


def _comparison_model_settings(experiment, comparison, case, name):
    """Build and validate one model's settings for the selected fold."""
    settings = deepcopy(experiment)
    settings["run"]["fold"] = case.fold
    settings["run"]["name"] = f"{experiment['run']['name']}-{name}-fold-{case.fold}"
    settings["run"]["test_checkpoint"] = "best"
    channels = case.layout.shape[-1]
    height, width = case.layout.shape[1:3]
    history = case.history
    if name == "fno":
        parameters = {
            "in_channels": history * channels + len(case.layout.static_channels),
            "out_channels": channels,
        }
    else:
        parameters = {
            "history": history,
            "channels_per_frame": channels,
            "grid_size": height if height == width else [height, width],
            "static_channels": len(case.layout.static_channels),
        }
    for key, value in comparison["model_parameters"][name].items():
        if key in parameters and value is None:
            continue
        parameters[key] = value
    settings["model"] = {"model": name, "parameters": parameters}
    if name != "lsno":
        settings["pretraining"]["enabled"] = False

    resolved = _experiment(settings, case.path / "config.json", None)
    model = _model(resolved, case)
    del model
    return resolved


def _same_comparison_plan(saved, current):
    """Require the same canonical configuration when resuming a campaign."""
    return saved == current


def _comparison_run(
    settings,
    case_index,
    *,
    resume,
    source_revisions,
    inspection_count=None,
    data_snapshot=None,
):
    """Train one model or verify a completed run during an explicit resume."""
    directory = _run_dir(settings)
    if resume and directory.exists() and _status(directory) == "completed":
        verify_run(directory, settings)
        _load_case(settings, directory, expected=data_snapshot)
        _checkpoint(settings, directory)
        if not (directory / "result.json").is_file():
            raise FileNotFoundError(
                f"missing completed run result: {directory / 'result.json'}"
            )
        _progress(settings, f"Reusing completed model run: {directory}")
        return directory
    artifact = check_output_tree(selected_case(settings).artifact_path)
    with tempfile.TemporaryDirectory(prefix=".run-config-", dir=artifact) as temporary:
        path = Path(temporary) / "config.json"
        path.write_text(json.dumps(settings))
        existing = directory.exists()
        return run_experiment(
            path,
            case_index,
            resume=resume and existing,
            source_revisions=None if existing else source_revisions,
            inspection_count=inspection_count,
            data_snapshot=data_snapshot,
        )


def _saved_comparison_snapshot(experiment, comparison, fold):
    """Recover one authoritative fold declaration from previously saved model runs."""
    snapshot = None
    for name in comparison["models"]:
        settings = deepcopy(experiment)
        settings["run"]["fold"] = fold
        settings["run"]["name"] = f"{experiment['run']['name']}-{name}-fold-{fold}"
        directory = _run_dir(settings)
        if not directory.exists():
            continue
        saved_settings = load_experiment(directory / "config.json")
        verify_run(directory, saved_settings)
        with (directory / "data.json").open(encoding="utf-8") as file:
            current = json.load(file)
        if snapshot is not None and snapshot != current:
            raise ValueError("comparison models have different saved source membership")
        snapshot = current
    return snapshot


def run_comparison(path, case_index, *, resume=False, source_revisions=None, only_fold=None):
    """Train configured models and compare their best checkpoints for one case.

    Each fold uses its saved train, validation and test memberships. The first
    configured number of train and validation records are plotted per model.
    After all models in a fold finish, their best validation checkpoints are
    compared on the first test record before the next fold starts. A resume
    verifies the saved comparison plan and completed runs before reuse. Setting
    only_fold limits execution while preserving the full configured fold plan.
    """
    _check_coordinator_environment()
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean")
    if resume and source_revisions is not None:
        raise ValueError("source revisions cannot be changed when resuming")
    plan = load_comparison(path, case_index=case_index)
    experiment = plan["experiment"]
    comparison = plan["comparison"]
    case_spec = selected_case(experiment)
    folds = case_spec.folds
    if only_fold is not None:
        if type(only_fold) is not int or only_fold not in folds:
            raise ValueError(f"only_fold must be one of the configured folds {folds}")
        folds = (only_fold,)
    print(f"[problem={experiment['run']['case']}] Starting problem", flush=True)
    _check_devices(experiment["execution"])
    preparation = check_case_paths(case_spec)
    output = _comparison_directory(preparation, experiment["run"]["name"])
    if resume:
        if not output.is_dir():
            raise FileNotFoundError(f"comparison does not exist: {output}")
        with (output / "plan.json").open(encoding="utf-8") as file:
            saved = json.load(file)
        if not _same_comparison_plan(saved["configuration"], plan):
            raise ValueError("comparison settings do not match the saved plan")
    count = comparison["trajectories_per_role"]
    expected = (
        _saved_comparison_snapshot(experiment, comparison, folds[0]) if resume else None
    )
    first_case = _comparison_case(experiment, folds[0], count, expected=expected)
    for name in comparison["models"]:
        _comparison_model_settings(experiment, comparison, first_case, name)
    if not resume:
        output.mkdir(parents=True)
    with _file_lock(output / ".comparison.lock", blocking=False):
        plan_path = output / "plan.json"
        if resume:
            with plan_path.open(encoding="utf-8") as file:
                saved = json.load(file)
            if not _same_comparison_plan(saved["configuration"], plan):
                raise ValueError("comparison settings do not match the saved plan")
            source_revisions = saved["source_revisions"]
        else:
            _write_json(
                plan_path, {"configuration": plan, "source_revisions": source_revisions}
            )
        first_snapshot = first_case.snapshot
        del first_case
        for fold in folds:
            expected = (
                first_snapshot
                if fold == folds[0]
                else (
                    _saved_comparison_snapshot(experiment, comparison, fold)
                    if resume
                    else None
                )
            )
            case = _comparison_case(experiment, fold, count, expected=expected)
            settings_by_model = {
                name: _comparison_model_settings(experiment, comparison, case, name)
                for name in comparison["models"]
            }
            snapshot = case.snapshot
            del case
            models = {}
            for name, settings in settings_by_model.items():
                _progress(settings, "Preparing model run")
                directory = _comparison_run(
                    settings,
                    case_index,
                    resume=resume,
                    source_revisions=source_revisions,
                    inspection_count=count,
                    data_snapshot=snapshot,
                )
                if not (directory / "plots" / "loss.png").is_file():
                    _loss_plot(settings, directory)
                case = _comparison_case(experiment, fold, count, expected=snapshot)
                inspection = directory / "plots" / "predictions" / "inspection.json"
                if resume or not inspection.is_file():
                    _inspection_images(settings, case, directory, count)
                del case
                models[name] = (settings, directory)
            case = _comparison_case(experiment, fold, count, expected=snapshot)
            _comparison_images(case, models, output / f"fold-{fold}")
            del case
    return output


def _comparison_directories(plan):
    """Return each case's comparison directory in configuration order."""
    experiment = plan["experiment"]
    name = experiment["run"]["name"]
    return [
        _comparison_directory(case["artifact_path"], name)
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
                path,
                index,
                resume=existing,
                source_revisions=None if existing else source_revisions,
            )
        )
    return outputs
