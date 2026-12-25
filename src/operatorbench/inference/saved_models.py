"""Discover saved checkpoints and restore their declared test membership."""

from collections import Counter
from dataclasses import replace
import json

from operatorbench.data.case_data import load_source_case, validate_snapshot
from operatorbench.experiments.experiment_config import selected_case


def selected_source_settings(settings):
    """Return the selected source declaration after checking its case and fold."""
    name = selected_case(settings).name
    return next(case for case in settings["data"]["cases"] if case["name"] == name)


def saved_runs(problem, fold):
    """Find saved model configurations and checkpoints for a fold."""
    runs_directory = problem / "runs"
    if not runs_directory.is_dir():
        raise FileNotFoundError(f"missing runs directory: {runs_directory}")
    runs = []
    for directory in sorted(runs_directory.iterdir()):
        if not directory.is_dir() or not (directory / "config.json").is_file():
            continue
        settings = json.loads((directory / "config.json").read_text())
        if settings["run"]["fold"] != fold:
            continue
        checkpoints = sorted((directory / "checkpoints").glob("best-epoch=*.ckpt"))
        if not checkpoints:
            last = directory / "checkpoints" / "last.ckpt"
            if not last.is_file():
                print(f"Skipping {directory.name}: no checkpoint", flush=True)
                continue
            checkpoints = [last]
        if len(checkpoints) > 1:
            raise ValueError(f"more than one best checkpoint found in {directory}")
        runs.append((settings, directory, checkpoints[0]))
    if not runs:
        raise ValueError(
            f"no saved model checkpoints found for fold {fold} in {runs_directory}"
        )
    return runs


def model_labels(runs):
    """Return display labels and one-based occurrence indexes in saved-run order."""
    counts = Counter(settings["model"]["model"] for settings, _, _ in runs)
    indexes = Counter()
    labels = []
    for settings, _, _ in runs:
        name = settings["model"]["model"]
        indexes[name] += 1
        label = name.upper()
        if counts[name] > 1:
            label += f" {indexes[name]}"
        labels.append((label, indexes[name]))
    return labels


def load_saved_test_case(problem, fold, settings, directory):
    """Restore authoritative saved membership using the supplied artifact folder."""
    spec = replace(selected_case(settings), artifact_path=problem)
    snapshot = json.loads((directory / "data.json").read_text())
    return load_source_case(
        spec,
        fold,
        expected=snapshot,
        require_prepared=True,
    )


def check_comparison_data(runs, case):
    """Require every model to declare the same saved task, roles and channel layout."""
    for settings, directory, _ in runs:
        spec = replace(selected_case(settings), artifact_path=case.path)
        snapshot = json.loads((directory / "data.json").read_text())
        validate_snapshot(spec, case.fold, snapshot)
        if snapshot != case.snapshot:
            raise ValueError(
                "models must use the same saved source, task, membership and layout"
            )
