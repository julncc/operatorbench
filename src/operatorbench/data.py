"""Prepare generated cases and load whole trajectories from a saved fold."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch

from datum.config import GeneratedSourceConfig
from datum.preparation import (
    GroupKFoldConfig,
    RepeatedHoldoutConfig,
    load_prepared,
    prepare_generated,
)


@dataclass(frozen=True)
class RoleData:
    """Trajectory tensor, optional static inputs and identities in the same order.

    Static inputs have shape (trajectory, x, y, channel) and are not forecast
    targets. None denotes a role without static conditioning.
    """

    trajectories: torch.Tensor
    record_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    static_fields: torch.Tensor | None = None


@dataclass(frozen=True)
class CaseData:
    """One saved fold and its train, validation and test trajectories."""

    name: str
    path: Path
    fold: int
    train: RoleData
    val: RoleData
    test: RoleData
    times: np.ndarray
    history: int


def _unique_keys(pairs):
    """Reject duplicate JSON keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file, object_pairs_hook=_unique_keys)


def _keys(value, required, label):
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required)
    if missing or unknown:
        raise ValueError(
            f"{label}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}"
        )


def _count(value, name, minimum):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _split_config(settings):
    if not isinstance(settings, dict):
        raise TypeError("split must be an object")
    values = dict(settings)
    policy = values.pop("policy", None)
    if policy == "group_kfold":
        return GroupKFoldConfig(**values)
    if policy == "repeated_holdout":
        return RepeatedHoldoutConfig(**values)
    raise ValueError("split.policy must be group_kfold or repeated_holdout")


def _case(config, name):
    _keys(config, ("workers", "fold", "split", "cases"), "configuration")
    _count(config["workers"], "workers", 1)
    _count(config["fold"], "fold", 0)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("case name must be a nonblank string")
    cases = config["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty list")
    names = []
    for case in cases:
        _keys(case, ("name", "path", "field", "source"), "case")
        for key in ("name", "path", "field"):
            if not isinstance(case[key], str) or not case[key].strip():
                raise ValueError(f"case.{key} must be a nonblank string")
        names.append(case["name"])
    if len(set(names)) != len(names):
        raise ValueError("case names must be unique")
    if name not in names:
        raise ValueError(f"unknown case: {name!r}")
    return cases[names.index(name)]


def _prepare(path, source, split, workers, source_settings):
    """Create a preparation once, or verify that its request matches."""
    if not path.exists() and not path.is_symlink():
        path.parent.mkdir(parents=True, exist_ok=True)
        prepare_generated(source, path, split=split, workers=workers)
    records, plan = load_prepared(path)
    saved = _read_json(path / "preparation.json")
    for name, expected in (("source", source_settings), ("split", asdict(split))):
        actual_json = json.dumps(saved[name], sort_keys=True, allow_nan=False)
        expected_json = json.dumps(expected, sort_keys=True, allow_nan=False)
        if actual_json != expected_json:
            raise ValueError(
                f"existing preparation {name} does not match configuration"
            )
    return records, plan


def _field(record, name):
    if name not in record.fields:
        raise ValueError(f"record {record.record_id!r} has no field {name!r}")
    field = record.fields[name]
    if (
        field.axes != ("time", "channel", "x", "y")
        or field.evolution_axis != "time"
        or field.channel_axis != "channel"
    ):
        raise ValueError(
            f"record {record.record_id!r} field must have (time, channel, x, y) axes"
        )
    if any(axis not in field.coordinates for axis in ("time", "x", "y")):
        raise ValueError(
            f"record {record.record_id!r} field must have time, x and y coordinates"
        )
    return field


def _check_field(field, expected):
    """Require a common tensor layout, physical coordinates and channel meaning."""
    if (
        field.values.shape != expected.values.shape
        or field.channel_names != expected.channel_names
        or field.unit != expected.unit
        or field.channel_units != expected.channel_units
        or field.coordinate_units != expected.coordinate_units
    ):
        raise ValueError(
            "all selected fields must have matching shapes, units and channels"
        )
    for axis in ("time", "x", "y"):
        if not np.array_equal(field.coordinates[axis], expected.coordinates[axis]):
            raise ValueError(
                f"all selected fields must have matching {axis} coordinates"
            )


def _role_data(references, records, field_name, expected, frames):
    arrays, selected = [], []
    for reference in references:
        record = records[reference.record_id]
        if record.ref != reference:
            raise ValueError(
                f"saved identity does not match record {reference.record_id!r}"
            )
        field = _field(record, field_name)
        if expected is None:
            expected = field
        _check_field(field, expected)
        if frames > len(field.times):
            raise ValueError(
                f"rollout.frames requests {frames} frames, but record "
                f"{record.record_id!r} has only {len(field.times)}"
            )
        arrays.append(field.values[:frames].transpose(0, 2, 3, 1))
        selected.append(record)
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.stack(arrays).astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("trajectory values must be finite in float32")
    return (
        RoleData(
            trajectories=torch.from_numpy(values),
            record_ids=tuple(record.record_id for record in selected),
            group_ids=tuple(record.group_id for record in selected),
            source_ids=tuple(record.source_id for record in selected),
        ),
        expected,
    )


def load_case(config_path, case_name):
    """Load or prepare a configured case and return one complete saved fold.

    The JSON contains data and rollout objects. Data declares workers, fold,
    split and cases. Rollout declares history and the total selected frames.
    A case declares name, path, field and GeneratedSourceConfig settings. Paths
    are relative to the JSON file. Existing preparations must match the source
    and split; workers may change. Missing preparations are generated once.

    Each role contains float32 tensors with axes (trajectory, time, x, y,
    channel) and matching record, group and source IDs. All fields must share
    shape, channel information, units and physical coordinates. This function
    loads all roles eagerly and keeps the first rollout.frames frames. The first
    history frames are context; all remaining frames are forecast targets.
    It does not create batches or apply normalization.
    """
    config_path = Path(config_path).resolve()
    experiment = _read_json(config_path)
    _keys(experiment, ("data", "rollout"), "experiment")
    _keys(experiment["rollout"], ("history", "frames"), "rollout")
    history = experiment["rollout"]["history"]
    frames = experiment["rollout"]["frames"]
    _count(history, "rollout.history", 1)
    _count(frames, "rollout.frames", 2)
    if history >= frames:
        raise ValueError("rollout.history must be less than rollout.frames")
    config = experiment["data"]
    case = _case(config, case_name)
    split = _split_config(config["split"])
    fold_count = (
        split.n_splits if isinstance(split, GroupKFoldConfig) else split.n_repeats
    )
    if config["fold"] >= fold_count:
        raise ValueError("fold exceeds configured fold count")
    _keys(
        case["source"],
        (
            "source_id",
            "provider",
            "problem",
            "n_records",
            "generation_seed",
            "parameters",
        ),
        "case.source",
    )
    source = GeneratedSourceConfig(**case["source"])
    if source.provider != "datum":
        raise ValueError("case.source.provider must be datum")
    path = (config_path.parent / case["path"]).resolve()
    source_settings = dict(case["source"])
    if source_settings["parameters"] is None:
        source_settings["parameters"] = {}
    records, plan = _prepare(path, source, split, config["workers"], source_settings)
    fold = plan.folds[config["fold"]]
    by_id = {record.record_id: record for record in records}
    expected, roles = None, {}
    for role in ("train", "val", "test"):
        roles[role], expected = _role_data(
            getattr(fold, role), by_id, case["field"], expected, frames
        )
    return CaseData(
        case_name,
        path,
        config["fold"],
        **roles,
        times=expected.times[:frames].copy(),
        history=history,
    )
