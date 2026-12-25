"""Adapt scientific records to forecast trajectories, one record at a time.

Generated and Well records share the same explicit field-axis contract. Selected
forecast fields become float32 arrays with axes (time, x, y, channel); x is the
model's height axis and y its width axis. Static conditioning fields are packed
separately as (x, y, channel), without repeating them through time. Physical
coordinates and component order are retained. This module does not interpret
boundaries, resample grids or time, normalize values, choose memberships, or
import a training framework.
"""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from datum.records import Field, Record
from datum.splits import RecordRef, _check_unique_record_ids, _records

from operatorbench.data.data_config import ForecastConfig

__all__ = ["Channel", "Trajectory", "adapt_record", "TrajectoryDataset"]

_COORDINATE_AXES = ("time", "x", "y")


@dataclass(frozen=True, slots=True)
class Channel:
    """One packed channel's field, declared component, and physical unit.

    A scalar has component=None. A channel-bearing field keeps its component
    names exactly; field and component names are separate to avoid ambiguous
    joined labels. A unit of None remains unknown.
    """

    field_name: str
    component: str | None
    unit: str | None


@dataclass(frozen=True, slots=True, eq=False)
class Trajectory:
    """An adapted record with caller-owned arrays and immutable source metadata.

    Obtain this result with adapt_record. Values have shape (time, x, y, channel)
    and C-contiguous float32 storage. Times retain float64 physical observations;
    x and y keep their coordinate dtype and order. All arrays are writable
    copies independent of the source. Context and targets are views of values.

    Channels follow requested field order, then each field's declared component
    order. Coordinate units describe time, x and y; absent units become None.
    Static_values stores selected conditioning fields once with shape
    (x, y, static_channel), independent writable float32 storage and descriptors
    in static_channels. Its final axis has length zero without conditioning.
    Static values are not forecast targets and are not repeated through time.
    Provenance and selected field metadata are immutable source declarations,
    not interpreted boundary rules. No source Field or Record arrays are kept.
    """

    values: np.ndarray
    times: np.ndarray
    x: np.ndarray
    y: np.ndarray
    channels: tuple[Channel, ...]
    coordinate_units: Mapping[str, str | None]
    ref: RecordRef
    source_id: str
    provenance: Mapping[str, object]
    field_metadata: Mapping[str, Mapping[str, object]]
    history: int
    static_values: np.ndarray
    static_channels: tuple[Channel, ...]

    @property
    def context(self) -> np.ndarray:
        """View the initial history frames in the adapted array."""
        return self.values[: self.history]

    @property
    def targets(self) -> np.ndarray:
        """View all selected observations after the history frames."""
        return self.values[self.history :]


def _forecast_field(record, name, frames):
    """Require a complete two-dimensional evolving field with physical axes."""
    label = f"record {record.record_id!r} field {name!r}"
    if name not in record.fields:
        raise ValueError(f"{label} is missing")
    selected = record.fields[name]
    if selected.evolution_axis != "time":
        raise ValueError(f"{label} must declare evolution_axis='time'")
    if selected.channel_axis in _COORDINATE_AXES:
        raise ValueError(f"{label} channel axis must be distinct from time, x and y")
    expected_axes = set(_COORDINATE_AXES)
    if selected.channel_axis is not None:
        expected_axes.add(selected.channel_axis)
    if set(selected.axes) != expected_axes:
        raise ValueError(
            f"{label} must have exactly time, x, y and its optional declared "
            f"channel axis; got {selected.axes!r}"
        )
    coordinates = selected.coordinates
    for axis in _COORDINATE_AXES:
        if axis not in coordinates:
            raise ValueError(f"{label} requires {axis!r} coordinates")
    if len(coordinates["time"]) < frames:
        raise ValueError(
            f"{label} has only {len(coordinates['time'])} frames, "
            f"but task.frames requests {frames}"
        )
    return selected


def _static_field(record, name):
    """Require a complete two-dimensional field without an evolution axis."""
    label = f"record {record.record_id!r} static field {name!r}"
    if name not in record.fields:
        raise ValueError(f"{label} is missing")
    selected = record.fields[name]
    if selected.evolution_axis is not None:
        raise ValueError(f"{label} must not declare an evolution axis")
    if selected.channel_axis in _COORDINATE_AXES:
        raise ValueError(f"{label} channel axis must be distinct from time, x and y")
    expected_axes = {"x", "y"}
    if selected.channel_axis is not None:
        expected_axes.add(selected.channel_axis)
    if set(selected.axes) != expected_axes:
        raise ValueError(
            f"{label} must have exactly x, y and its optional declared "
            f"channel axis; got {selected.axes!r}"
        )
    for axis in ("x", "y"):
        if axis not in selected.coordinates:
            raise ValueError(f"{label} requires {axis!r} coordinates")
    return selected


def _check_alignment(selected, expected, frames, label, *, axes=_COORDINATE_AXES):
    """Require selected fields to describe the same observed grid and times."""
    coordinates = selected.coordinates
    expected_coordinates = expected.coordinates
    for axis in axes:
        actual = coordinates[axis]
        reference = expected_coordinates[axis]
        if axis == "time":
            actual, reference = actual[:frames], reference[:frames]
        if not np.array_equal(actual, reference):
            raise ValueError(f"{label} has mismatched {axis!r} coordinates")
        if selected.coordinate_units.get(axis) != expected.coordinate_units.get(axis):
            raise ValueError(f"{label} has mismatched {axis!r} coordinate units")


def _channels(name, selected):
    """Describe channels in the source's declared order, keeping unknown units."""
    if selected.channel_axis is None:
        return (Channel(name, None, selected.unit),)
    units = selected.channel_units
    if units is None:
        units = (selected.unit,) * len(selected.channel_names)
    return tuple(
        Channel(name, component, unit)
        for component, unit in zip(selected.channel_names, units)
    )


def _field_values(selected: Field, axes: tuple[str, ...]) -> np.ndarray:
    """View named physical axes followed by channels without regridding."""
    if selected.channel_axis is not None:
        axes += (selected.channel_axis,)
    permutation = tuple(selected.axes.index(axis) for axis in axes)
    values = selected.values.transpose(permutation)
    if selected.channel_axis is None:
        values = values[..., np.newaxis]
    return values


def _copy_field_values(destination, values, label):
    """Copy selected values into float32 storage and reject conversion overflow."""
    with np.errstate(over="ignore", invalid="ignore"):
        destination[...] = values
    if not np.isfinite(destination).all():
        raise ValueError(f"{label} values must be finite in float32")


def adapt_record(record: Record, task: ForecastConfig) -> Trajectory:
    """Pack complete selected fields and split their initial frames for forecasting.

    Require time/x/y axes and optionally one explicitly declared channel axis,
    in any storage order. Static fields cannot be forecast targets. Separately
    selected static_fields require x/y axes and an optional declared channel
    axis, with no evolution axis. Spatially incomplete and extra-axis fields are
    rejected; there is no inferred broadcasting or tensor flattening. All selected
    fields must agree on x/y coordinates and coordinate units. Forecast fields
    must also agree on the requested time prefix and provide at least task.frames
    observations. Unselected
    fields and observations after that prefix do not participate in alignment.

    Preserve requested field order, native component order, identities, units,
    provenance and physical coordinates. Unknown units remain unknown. Return
    independent float32 values and reject conversion overflow. Each record keeps
    its own timeline and grid; this call does not compare different trajectories
    or certify their compatibility with a particular model or batch.
    """
    if not isinstance(record, Record):
        raise TypeError("record must be a Record")
    if not isinstance(task, ForecastConfig):
        raise TypeError("task must be a ForecastConfig")
    selected_fields = []
    channels = []
    for name in task.fields:
        selected = _forecast_field(record, name, task.frames)
        if selected_fields:
            label = f"record {record.record_id!r} field {name!r}"
            _check_alignment(selected, selected_fields[0], task.frames, label)
        selected_fields.append(selected)
        channels.extend(_channels(name, selected))

    coordinates = selected_fields[0].coordinates
    shape = (task.frames, len(coordinates["x"]), len(coordinates["y"]), len(channels))
    values = np.empty(shape, dtype=np.float32)
    start = 0
    for name, selected in zip(task.fields, selected_fields):
        packed = _field_values(selected, _COORDINATE_AXES)[: task.frames]
        stop = start + packed.shape[-1]
        destination = values[..., start:stop]
        _copy_field_values(
            destination, packed, f"record {record.record_id!r} field {name!r}"
        )
        start = stop

    static_fields = []
    static_channels = []
    for name in task.static_fields:
        selected = _static_field(record, name)
        label = f"record {record.record_id!r} static field {name!r}"
        _check_alignment(
            selected, selected_fields[0], task.frames, label, axes=("x", "y")
        )
        static_fields.append(selected)
        static_channels.extend(_channels(name, selected))
    static_shape = (shape[1], shape[2], len(static_channels))
    static_values = np.empty(static_shape, dtype=np.float32)
    start = 0
    for name, selected in zip(task.static_fields, static_fields):
        packed = _field_values(selected, ("x", "y"))
        stop = start + packed.shape[-1]
        destination = static_values[..., start:stop]
        _copy_field_values(
            destination, packed, f"record {record.record_id!r} static field {name!r}"
        )
        start = stop

    coordinate_units = {
        axis: selected_fields[0].coordinate_units.get(axis) for axis in _COORDINATE_AXES
    }
    return Trajectory(
        values=values,
        times=coordinates["time"][: task.frames].copy(),
        x=coordinates["x"].copy(),
        y=coordinates["y"].copy(),
        channels=tuple(channels),
        coordinate_units=MappingProxyType(coordinate_units),
        ref=record.ref,
        source_id=record.source_id,
        provenance=record.provenance,
        field_metadata=MappingProxyType(
            {
                name: selected.metadata
                for name, selected in zip(
                    task.fields + task.static_fields, selected_fields + static_fields
                )
            }
        ),
        history=task.history,
        static_values=static_values,
        static_channels=tuple(static_channels),
    )


@dataclass(frozen=True, slots=True)
class TrajectoryDataset:
    """Adapt one explicitly assigned record per access, without caching arrays.

    References must be a nonempty ordered list or tuple of unique RecordRef
    values; records in one role may share a group. They are copied into a tuple.
    Pass a role from a validated FoldMembership to preserve its official or
    generated assignment. This class does not construct or compare split roles.

    Construction and len() perform no reads. Each Python integer index (including
    negative indices) calls read_record(record_id) once, verifies both record and
    group identity, then adapts that record. Invalid indices fail before I/O.
    Reader errors propagate, including during iteration. Slices are unsupported.
    There is no hidden reference trajectory or access-order-dependent schema.

    A WellCollection.read callback loads a complete trajectory, all its fields
    and times, before adaptation. A generated-record mapping's __getitem__ can
    use already loaded records. This class retains the callback, so its memory
    and multiprocessing serialization requirements remain those of the caller's
    reader. It neither opens files itself nor makes eager readers lazy on disk.
    """

    references: tuple[RecordRef, ...] | list[RecordRef]
    read_record: Callable[[str], Record] = field(repr=False)
    task: ForecastConfig

    def __post_init__(self):
        if not isinstance(self.references, (list, tuple)):
            raise TypeError("references must be an ordered list or tuple")
        references = _records(self.references, "trajectory references")
        _check_unique_record_ids(references, label="trajectory references")
        if not callable(self.read_record):
            raise TypeError("read_record must be callable")
        if not isinstance(self.task, ForecastConfig):
            raise TypeError("task must be a ForecastConfig")
        object.__setattr__(self, "references", references)

    def __len__(self) -> int:
        return len(self.references)

    def __getitem__(self, index: int) -> Trajectory:
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("trajectory index must be a Python integer")
        reference = self.references[index]
        record = self.read_record(reference.record_id)
        if not isinstance(record, Record):
            raise TypeError(
                f"reader for record {reference.record_id!r} must return a Record"
            )
        if record.ref != reference:
            raise ValueError(
                f"loaded record identity {record.ref!r} does not match "
                f"trajectory reference {reference!r}"
            )
        return adapt_record(record, self.task)

    def __iter__(self) -> Iterator[Trajectory]:
        for index in range(len(self)):
            yield self[index]
