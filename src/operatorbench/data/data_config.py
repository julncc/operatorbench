"""Declare experiment data sources, membership policies and forecast tasks.

Each case has its own source, split policy and selected folds. Generated cases
use Datum group k-fold or repeated holdout settings. Well cases use the native
train/valid/test assignment once, addressed as fold zero. Forecast settings
select ordered complete fields and the first stored frames of each trajectory.

This module validates declarations only. It does not read or generate records,
assign memberships, normalize values or construct models. Actual field names,
component counts, evolution axes, grids and physical timestamps are validated
when records are adapted for training. Model boundary handling is separate.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from datum.config import (
    GeneratedSourceConfig,
    WellSourceConfig,
    _absolute_base_dir,
    _check_integer,
    _path,
    _source_path,
)
from datum.preparation import GroupKFoldConfig, RepeatedHoldoutConfig
from datum.records import _check_name, _ordered_names

__all__ = [
    "ForecastConfig",
    "OfficialSplitConfig",
    "CaseConfig",
    "parse_case_config",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class ForecastConfig:
    """Select complete fields in channel order and an initial trajectory prefix.

    ``fields`` is a nonempty ordered list or tuple of distinct field names.
    Each selected vector or channel-bearing field contributes all its components
    in their declared order. A scalar field contributes one channel. Components
    are not selected by position or inferred from names here.

    The first ``frames`` stored observations are selected. The first ``history``
    observations form the context; the remaining observations are targets.
    These are frame counts, not physical durations. No temporal interpolation,
    stride, normalization or spatial resampling is declared. Static fields are
    not valid forecast targets; the record adapter must check evolution axes,
    available frames and the physical timeline before training.

    ``static_fields`` selects distinct spatial fields supplied to each model
    step as conditioning inputs. It defaults to no conditioning. These fields
    cannot also be forecast targets and are never repeated over stored time.
    """

    fields: tuple[str, ...] | list[str]
    history: int
    frames: int
    static_fields: tuple[str, ...] | list[str] = ()

    def __post_init__(self):
        fields = _ordered_names(self.fields, "task.fields")
        if not fields:
            raise ValueError("task.fields must contain at least one field")
        _check_integer(self.history, "task.history", minimum=1)
        _check_integer(self.frames, "task.frames", minimum=2)
        if self.history >= self.frames:
            raise ValueError("task.history must be less than task.frames")
        static_fields = _ordered_names(self.static_fields, "task.static_fields")
        if set(fields) & set(static_fields):
            raise ValueError("task.static_fields must not overlap task.fields")
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "static_fields", static_fields)


@dataclass(frozen=True, slots=True, kw_only=True)
class OfficialSplitConfig:
    """Use all native Well train/valid/test memberships without resampling.

    This policy has no seed, counts or repeat controls. Its sole assignment is
    addressed as fold zero; the native valid role maps to the experiment's val
    role. Directory contents and membership are checked by the separate indexer.
    """

    policy: str = field(default="official", init=False)


def _folds(values):
    """Copy ordered, distinct nonnegative assignment indices."""
    if not isinstance(values, (list, tuple)):
        raise TypeError("folds must be a list or tuple")
    if not values:
        raise ValueError("folds must not be empty")
    for value in values:
        _check_integer(value, "folds entry", minimum=0)
    if len(set(values)) != len(values):
        raise ValueError("folds must not contain duplicates")
    return tuple(values)


def _check_membership(source, split, folds):
    """Validate source-policy compatibility and the requested assignments."""
    if isinstance(source, WellSourceConfig):
        if not isinstance(split, OfficialSplitConfig):
            raise ValueError("Well sources require the official split policy")
        if folds != (0,):
            raise ValueError("official membership requires folds=(0,)")
        return

    if source.provider != "datum":
        raise ValueError("generated source.provider must be 'datum'")
    if isinstance(split, GroupKFoldConfig):
        count = split.n_splits
        if count > source.n_records:
            raise ValueError("n_splits exceeds the requested number of records")
    elif isinstance(split, RepeatedHoldoutConfig):
        count = split.n_repeats
        if split.n_val_groups + split.n_test_groups >= source.n_records:
            raise ValueError("holdout group counts must leave records for training")
    else:
        raise ValueError("generated sources require group_kfold or repeated_holdout")
    if any(index >= count for index in folds):
        raise ValueError("folds entry exceeds the configured assignment count")


@dataclass(frozen=True, slots=True, kw_only=True)
class CaseConfig:
    """One source and forecast task with an explicit membership selection.

    ``artifact_path`` is an absolute writable-output location declaration,
    separate from a Well source's raw ``data_path``. No path is opened or
    checked for existence, permissions, containment or filesystem aliases.
    Identical declared input/output paths are rejected. The executing loader
    must check the actual locations before writing experiment artifacts.

    Generated sources support Datum group k-fold and repeated holdout. ``folds``
    selects unique assignment indices in execution order. Their record-count
    bounds rule out impossible requests, but actual scientific group counts
    remain a preparation-time check. Well sources require OfficialSplitConfig
    and exactly ``folds=(0,)``. This does not construct or save membership.

    Source, task and split values are immutable declarations; caller-owned field
    and fold lists are copied. Generation workers belong to execution settings,
    not this scientific case description. Recipe availability and parameters
    are checked when generation runs, just as in GeneratedSourceConfig.
    """

    name: str
    artifact_path: str | Path
    source: GeneratedSourceConfig | WellSourceConfig
    split: GroupKFoldConfig | RepeatedHoldoutConfig | OfficialSplitConfig
    task: ForecastConfig
    folds: tuple[int, ...] | list[int]

    def __post_init__(self):
        _check_name(self.name, "case.name")
        path = _path(self.artifact_path, "artifact_path")
        if not path.is_absolute():
            raise ValueError("artifact_path must be absolute")
        if not isinstance(self.source, (GeneratedSourceConfig, WellSourceConfig)):
            raise TypeError(
                "source must be a GeneratedSourceConfig or WellSourceConfig"
            )
        if not isinstance(
            self.split, (GroupKFoldConfig, RepeatedHoldoutConfig, OfficialSplitConfig)
        ):
            raise TypeError("split must be a generated or official split configuration")
        if not isinstance(self.task, ForecastConfig):
            raise TypeError("task must be a ForecastConfig")
        folds = _folds(self.folds)
        _check_membership(self.source, self.split, folds)
        if isinstance(self.source, WellSourceConfig) and path == self.source.data_path:
            raise ValueError("artifact_path must differ from the Well data_path")
        object.__setattr__(self, "artifact_path", path)
        object.__setattr__(self, "folds", folds)


def _object(value, required, optional, label):
    """Copy a mapping after rejecting missing, unknown or nonstring keys."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    if any(not isinstance(key, str) for key in value):
        raise TypeError(f"{label} keys must be strings")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(
            f"{label}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}"
        )
    return dict(value)


def _source(value, base_dir):
    """Parse the explicit source discriminator and reuse Datum declarations."""
    if not isinstance(value, Mapping):
        raise TypeError("source must be a mapping")
    kind, provider = value.get("kind"), value.get("provider")
    if kind == "generated":
        options = _object(
            value,
            (
                "kind",
                "provider",
                "source_id",
                "problem",
                "n_records",
                "generation_seed",
            ),
            ("parameters",),
            "source",
        )
        del options["kind"]
        if provider != "datum":
            raise ValueError("generated source.provider must be 'datum'")
        return GeneratedSourceConfig(**options)
    if kind != "external" or provider != "the_well":
        raise ValueError(
            "source requires kind='generated', provider='datum' or "
            "kind='external', provider='the_well'"
        )
    options = _object(
        value,
        ("kind", "provider", "source_id", "dataset_id", "dataset_name", "data_path"),
        ("revision", "nonfinite_policy"),
        "source",
    )
    del options["kind"], options["provider"]
    return WellSourceConfig(**options, base_dir=base_dir)


def _split(value):
    """Parse one policy without drawing any assignments."""
    if not isinstance(value, Mapping):
        raise TypeError("split must be a mapping")
    policy = value.get("policy")
    if policy == "official":
        _object(value, ("policy",), (), "split")
        return OfficialSplitConfig()
    if policy == "group_kfold":
        options = _object(value, ("policy", "n_splits", "seed"), (), "split")
        del options["policy"]
        return GroupKFoldConfig(**options)
    if policy == "repeated_holdout":
        options = _object(
            value,
            (
                "policy",
                "n_repeats",
                "n_val_groups",
                "n_test_groups",
                "test_policy",
                "seed",
            ),
            (),
            "split",
        )
        del options["policy"]
        return RepeatedHoldoutConfig(**options)
    raise ValueError("split.policy must be official, group_kfold or repeated_holdout")


def parse_case_config(value, *, base_dir=None) -> CaseConfig:
    """Parse one case mapping without file I/O, generation or model imports.

    Required keys are name, artifact_path, source, split, task and folds.
    Source declares kind='generated', provider='datum' plus GeneratedSourceConfig
    inputs, or kind='external', provider='the_well' plus WellSourceConfig inputs.
    Generated parameters and the Well revision are optional. Source base_dir
    is supplied only through this function's keyword, never inside the mapping.
    Split declares its policy and the corresponding Datum parameters; official
    permits only the policy key. Task declares fields, history and frames, with
    optional static_fields for spatial conditioning inputs. Well sources may
    declare nonfinite_policy for explicit handling of nonfinite field values.
    Missing and unknown keys are rejected at every level.

    Relative artifact_path and Well data_path require an absolute base_dir.
    Joining preserves '..' and literal environment/home markers; no symlinks
    are resolved. Absolute paths require no base. The input is not mutated.
    Parsing neither loads JSON nor verifies membership or record contents.
    """
    options = _object(
        value, ("name", "artifact_path", "source", "split", "task", "folds"), (), "case"
    )
    base = _absolute_base_dir(base_dir)
    path = _source_path(options["artifact_path"], base, "artifact_path")
    source = _source(options["source"], base)
    split = _split(options["split"])
    task_options = _object(
        options["task"], ("fields", "history", "frames"), ("static_fields",), "task"
    )
    task = ForecastConfig(**task_options)
    return CaseConfig(
        name=options["name"],
        artifact_path=path,
        source=source,
        split=split,
        task=task,
        folds=options["folds"],
    )
