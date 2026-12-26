"""Assemble generated or external forecast cases with explicit replay identity.

Generated preparations retain eager tensors for training and transport
pretraining. Well cases retain their official index and load trajectories on
demand. A small JSON snapshot describes the selected task, membership and layout;
the caller saves it with the run. Replay compares declarations and membership
before reading trajectory arrays and never regenerates missing saved data.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
import torch

from datum.config import WellSourceConfig
from datum.manifests import load_split
from datum.preparation import load_prepared, prepare_generated
from datum.sources.well import index_well
from datum.splits import FoldMembership, RecordRef

from operatorbench.data.batches import TrajectoryLayout
from operatorbench.data.containers import CaseData, RoleData
from operatorbench.utils import checked_output_path, read_json
from operatorbench.data.data_config import CaseConfig
from operatorbench.data.trajectories import Channel, TrajectoryDataset, adapt_record

_ROLES = ("train", "val", "test")
_SNAPSHOT_KEYS = {"schema", "source", "task", "split", "fold", "membership", "layout"}


def _json_values(value):
    """Copy immutable source metadata into ordinary JSON containers."""
    if isinstance(value, Mapping):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_values(item) for item in value]
    return value


def _same_json(actual, expected):
    """Compare JSON declarations without treating booleans as integer values."""
    return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
        expected, sort_keys=True, allow_nan=False
    )


def _keys(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"{label} must contain exactly {sorted(names)}")


def _check_fold(spec, fold):
    if not isinstance(spec, CaseConfig):
        raise TypeError("spec must be a CaseConfig")
    if not isinstance(fold, int) or isinstance(fold, bool):
        raise TypeError("fold must be a Python integer")
    if fold not in spec.folds:
        raise ValueError("fold must be selected in case.folds")


def check_case_paths(spec):
    """Resolve output location and reject overlap with raw Well data before writes.

    Both containment directions are rejected, including existing symlink aliases
    and unresolved child paths beneath them. Output paths cannot contain symbolic
    links, even when their targets are outside the raw collection. This check
    does not create folders, acquire locks or guarantee safety against concurrent
    filesystem changes.
    """
    if not isinstance(spec, CaseConfig):
        raise TypeError("spec must be a CaseConfig")
    output = spec.artifact_path.resolve()
    if isinstance(spec.source, WellSourceConfig):
        source = spec.source.data_path.resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("artifact_path and raw Well data_path must not overlap")
    return checked_output_path(spec.artifact_path, root=spec.artifact_path)


def _source_description(source):
    description = {
        "kind": source.kind,
        "provider": source.provider,
        "source_id": source.source_id,
    }
    if isinstance(source, WellSourceConfig):
        description.update(
            dataset_id=source.dataset_id,
            dataset_name=source.dataset_name,
            data_path=str(source.data_path.resolve()),
            revision=source.revision,
            nonfinite_policy=source.nonfinite_policy,
        )
    else:
        description.update(
            problem=source.problem,
            n_records=source.n_records,
            generation_seed=source.generation_seed,
            parameters=_json_values(source.parameters),
        )
    return description


def _declaration(spec, fold):
    return {
        "schema": 2,
        "source": _source_description(spec.source),
        "task": _json_values(asdict(spec.task)),
        "split": _json_values(asdict(spec.split)),
        "fold": fold,
    }


def _membership_description(membership):
    return {
        role: [asdict(reference) for reference in getattr(membership, role)]
        for role in _ROLES
    }


def _layout_description(layout):
    return _json_values(asdict(layout))


def _saved_membership(value, fold):
    _keys(value, _ROLES, "saved membership")
    roles = {}
    for role in _ROLES:
        if not isinstance(value[role], list):
            raise TypeError(f"saved {role} membership must be a list")
        references = []
        for reference in value[role]:
            _keys(reference, ("record_id", "group_id"), "saved reference")
            references.append(RecordRef(**reference))
        roles[role] = references
    return FoldMembership(index=fold, **roles)


def _saved_layout(value, task):
    _keys(
        value,
        ("shape", "channels", "coordinate_units", "static_channels"),
        "saved layout",
    )
    channel_groups = {}
    for name in ("channels", "static_channels"):
        if not isinstance(value[name], list):
            raise TypeError(f"saved layout {name} must be a list")
        channel_groups[name] = []
        for channel in value[name]:
            _keys(channel, ("field_name", "component", "unit"), "saved channel")
            channel_groups[name].append(Channel(**channel))
    layout = TrajectoryLayout(
        value["shape"],
        channel_groups["channels"],
        value["coordinate_units"],
        static_channels=channel_groups["static_channels"],
    )
    if layout.shape[0] != task.frames:
        raise ValueError("saved layout does not match the selected task")
    selections = (
        (layout.channels, task.fields),
        (layout.static_channels, task.static_fields),
    )
    for channels, selected in selections:
        fields = []
        for channel in channels:
            if not fields or fields[-1] != channel.field_name:
                fields.append(channel.field_name)
        if tuple(fields) != selected:
            raise ValueError("saved layout does not match the selected task")
    return layout


def validate_snapshot(spec, fold, snapshot):
    """Validate saved source/task declarations, role identities and batch layout.

    This validates the supplied snapshot, not the live collection or numerical
    bytes. It neither reads trajectory arrays nor writes files. The loader must
    separately compare the saved membership with the source's current index.
    """
    _check_fold(spec, fold)
    _keys(snapshot, _SNAPSHOT_KEYS, "case snapshot")
    for name, expected in _declaration(spec, fold).items():
        if not _same_json(snapshot[name], expected):
            raise ValueError(
                f"saved case {name} does not match the selected configuration"
            )
    _saved_membership(snapshot["membership"], fold)
    _saved_layout(snapshot["layout"], spec.task)
    json.dumps(snapshot, allow_nan=False)


def _check_saved_membership(expected, membership):
    if expected is not None and not _same_json(
        expected["membership"], _membership_description(membership)
    ):
        raise ValueError("saved case membership does not match the source membership")


@dataclass(frozen=True, slots=True)
class SourceCase:
    """One selected assignment, its trajectory roles and replay metadata.

    Obtain this result with load_source_case. Generated roles are eager RoleData;
    Well roles are TrajectoryDataset objects. The snapshot owns JSON containers,
    contains no arrays and is intended for immediate run persistence. Identity
    lookup uses declared membership and the source alias without reading data.
    """

    spec: CaseConfig
    membership: FoldMembership
    layout: TrajectoryLayout
    train: RoleData | TrajectoryDataset
    val: RoleData | TrajectoryDataset
    test: RoleData | TrajectoryDataset
    eager: CaseData | None
    snapshot: dict

    @property
    def name(self):
        return self.spec.name

    @property
    def path(self):
        return self.spec.artifact_path

    @property
    def fold(self):
        return self.membership.index

    @property
    def history(self):
        return self.spec.task.history

    def _references(self, role):
        if role not in _ROLES:
            raise ValueError("role must be train, val or test")
        return getattr(self.membership, role)

    def role_count(self, role):
        return len(self._references(role))

    def identity(self, role, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("trajectory index must be a Python integer")
        reference = self._references(role)[index]
        return {
            "index": index,
            "record_id": reference.record_id,
            "group_id": reference.group_id,
            "source_id": self.spec.source.source_id,
        }

    def trajectory(self, role, index):
        """Read dynamic and static CPU tensors together, sharing source storage.

        Return (values, static_fields), with None for absent static inputs.
        A lazy trajectory is read only once for both arrays.
        """
        identity = self.identity(role, index)
        data = getattr(self, role)
        if self.eager is not None:
            static = None if data.static_fields is None else data.static_fields[index]
            return data.trajectories[index], static
        trajectory = data[index]
        if TrajectoryLayout.from_trajectory(trajectory) != self.layout:
            raise ValueError(
                f"{role} record {identity['record_id']!r} does not match the trajectory layout"
            )
        static = (
            torch.from_numpy(trajectory.static_values)
            if trajectory.static_channels
            else None
        )
        return torch.from_numpy(trajectory.values), static


def _generated_preparation(spec, path, workers, require_prepared):
    exists = path.exists() or path.is_symlink()
    if not exists:
        if require_prepared:
            raise FileNotFoundError(f"missing saved generated preparation: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        prepare_generated(spec.source, path, split=spec.split, workers=workers)
    saved = read_json(path / "preparation.json")
    source = _source_description(spec.source)
    del source["kind"]
    for name, expected in (("source", source), ("split", asdict(spec.split))):
        if not _same_json(saved[name], _json_values(expected)):
            raise ValueError(
                f"existing preparation {name} does not match configuration"
            )
    return load_split(path / "split.csv")


def _eager_roles(records, membership, task, layout):
    by_id = {record.record_id: record for record in records}
    roles = {}
    times = None
    for role in _ROLES:
        references = getattr(membership, role)
        arrays = None
        static_arrays = None
        source_ids = []
        for index, reference in enumerate(references):
            record = by_id[reference.record_id]
            if record.ref != reference:
                raise ValueError(
                    f"saved identity does not match record {reference.record_id!r}"
                )
            trajectory = adapt_record(record, task)
            actual = TrajectoryLayout.from_trajectory(trajectory)
            if layout is None:
                layout = actual
            if actual != layout:
                raise ValueError(
                    f"record {reference.record_id!r} does not match the trajectory layout"
                )
            if arrays is None:
                arrays = np.empty((len(references), *layout.shape), dtype=np.float32)
                if layout.static_channels:
                    static_arrays = np.empty(
                        (len(references), *trajectory.static_values.shape),
                        dtype=np.float32,
                    )
            arrays[index] = trajectory.values
            if static_arrays is not None:
                static_arrays[index] = trajectory.static_values
            source_ids.append(trajectory.source_id)
            if times is None:
                times = trajectory.times
        roles[role] = RoleData(
            torch.from_numpy(arrays),
            tuple(reference.record_id for reference in references),
            tuple(reference.group_id for reference in references),
            tuple(source_ids),
            static_fields=(
                None if static_arrays is None else torch.from_numpy(static_arrays)
            ),
        )
    return roles, layout, times


def load_source_case(spec, fold, *, workers=1, expected=None, require_prepared=False):
    """Assemble a selected generated fold or the Well's official assignment.

    Fresh generated cases are prepared once and adapted eagerly using the same
    field-packing rules as Well records. Existing generated preparations must
    match the requested source and split. Well indexing reads headers only;
    fresh cases read the first training trajectory once to establish layout.

    With expected metadata, validate the declaration and exact ordered membership
    before reading trajectory arrays. Well replay restores its saved layout
    without probing values; each later trajectory access validates that layout.
    Replay never generates a missing preparation, even when require_prepared is
    false. The caller owns snapshot persistence and writer coordination.

    require_prepared prevents initial generated preparation. Well data is always
    external: no artifact directory or copy of its numerical arrays is created.
    Snapshots identify declared locations and channel meaning, not content hashes.
    """
    _check_fold(spec, fold)
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive Python integer")
    if not isinstance(require_prepared, bool):
        raise TypeError("require_prepared must be a boolean")
    path = check_case_paths(spec)
    spec = replace(spec, artifact_path=path)
    if expected is not None:
        validate_snapshot(spec, fold, expected)
    layout = None if expected is None else _saved_layout(expected["layout"], spec.task)
    eager = None
    if isinstance(spec.source, WellSourceConfig):
        collection = index_well(spec.source)
        membership = collection.membership
        _check_saved_membership(expected, membership)
        roles = {
            role: TrajectoryDataset(
                getattr(membership, role), collection.read, spec.task
            )
            for role in _ROLES
        }
        if layout is None:
            layout = TrajectoryLayout.from_trajectory(roles["train"][0])
    else:
        plan = _generated_preparation(
            spec, path, workers, require_prepared or expected is not None
        )
        membership = plan.folds[fold]
        _check_saved_membership(expected, membership)
        records, checked_plan = load_prepared(path)
        if checked_plan.folds[fold] != membership:
            raise ValueError("generated membership changed while loading preparation")
        roles, layout, times = _eager_roles(records, membership, spec.task, layout)
        eager = CaseData(
            spec.name, path, fold, **roles, times=times, history=spec.task.history
        )
    snapshot = _declaration(spec, fold)
    snapshot["membership"] = _membership_description(membership)
    snapshot["layout"] = _layout_description(layout)
    if expected is not None and not _same_json(snapshot, expected):
        raise ValueError("saved case snapshot does not match the loaded case")
    return SourceCase(spec, membership, layout, **roles, eager=eager, snapshot=snapshot)
