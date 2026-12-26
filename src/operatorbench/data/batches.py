"""Batch eager tensors or on-demand trajectories for autoregressive rollouts.

Membership and execution settings are checked before iteration. Lazy loaders
use an explicit shared layout so setup never scans records for shapes. Training
windows share each source read within a batch and retain one recent trajectory
per lazy worker. Evaluation keeps one fixed forecast per source.
Distributed loaders pad equal rank lengths; held-out repeats carry a validity
mask so they synchronize execution without contributing to reported metrics.
"""

from dataclasses import dataclass
from itertools import combinations
import multiprocessing
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from datum.records import _check_name

from operatorbench.data.containers import CaseData
from operatorbench.data.trajectories import Channel, Trajectory, TrajectoryDataset
from operatorbench.data.windows import TrainingWindows, TrajectoryWindowSampler


def _layout_channels(values, label):
    """Copy ordered channel declarations after checking names and identities."""
    if not isinstance(values, (tuple, list)):
        raise TypeError(f"{label} must be an ordered list or tuple")
    identities = set()
    for channel in values:
        if not isinstance(channel, Channel):
            raise TypeError(f"{label} must contain Channel descriptions")
        _check_name(channel.field_name, "channel field name")
        for name, value in (("component", channel.component), ("unit", channel.unit)):
            if value is not None:
                _check_name(value, f"channel {name}")
        identity = (channel.field_name, channel.component)
        if identity in identities:
            raise ValueError(f"duplicate layout channel: {identity!r}")
        identities.add(identity)
    return tuple(values)


@dataclass(frozen=True, slots=True)
class TrajectoryLayout:
    """The common tensor shape, channel meaning and coordinate units of a run.

    Shape is (time, x, y, channel), with at least two frames. Coordinate units
    are ordered (time, x, y); None remains unknown. Channels keep separate field
    and component names and value units. Lists are copied into immutable tuples.
    Static_channels describes separate (x, y, static_channel) conditioning
    arrays; these channels do not contribute to shape's forecast channel count.

    Use from_trajectory on an explicitly read training example, or reconstruct
    the layout from known metadata. This object contains no trajectory arrays.
    Physical coordinate values and timestamps may differ between samples;
    matching this layout establishes batch compatibility, not model suitability.
    """

    shape: tuple[int, int, int, int]
    channels: tuple[Channel, ...]
    coordinate_units: tuple[str | None, str | None, str | None]
    static_channels: tuple[Channel, ...] = ()

    def __post_init__(self):
        if not isinstance(self.shape, (tuple, list)) or len(self.shape) != 4:
            raise ValueError("layout.shape must contain time, x, y and channel sizes")
        for size in self.shape:
            _integer(size, "layout.shape entry", 1)
        if self.shape[0] < 2:
            raise ValueError("layout.shape must contain at least two time frames")
        channels = _layout_channels(self.channels, "layout.channels")
        static_channels = _layout_channels(
            self.static_channels, "layout.static_channels"
        )
        if len(channels) != self.shape[-1]:
            raise ValueError("layout.channels must match the channel count")
        if {channel.field_name for channel in channels} & {
            channel.field_name for channel in static_channels
        }:
            raise ValueError("layout static and forecast fields must not overlap")
        if (
            not isinstance(self.coordinate_units, (tuple, list))
            or len(self.coordinate_units) != 3
        ):
            raise ValueError("layout.coordinate_units must contain time, x and y units")
        for unit in self.coordinate_units:
            if unit is not None:
                _check_name(unit, "coordinate unit")
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "static_channels", static_channels)
        object.__setattr__(self, "coordinate_units", tuple(self.coordinate_units))

    @classmethod
    def from_trajectory(cls, trajectory):
        """Extract small layout metadata without copying or scanning field values."""
        if not isinstance(trajectory, Trajectory):
            raise TypeError("trajectory must be a Trajectory")
        if (
            not isinstance(trajectory.values, np.ndarray)
            or trajectory.values.dtype != np.float32
        ):
            raise TypeError("trajectory values must be a float32 NumPy array")
        if (
            not isinstance(trajectory.static_values, np.ndarray)
            or trajectory.static_values.dtype != np.float32
        ):
            raise TypeError("trajectory static values must be a float32 NumPy array")
        expected_static_shape = (
            *trajectory.values.shape[1:3],
            len(trajectory.static_channels),
        )
        if trajectory.static_values.shape != expected_static_shape:
            raise ValueError(
                "trajectory static values must match its grid and static channels"
            )
        return cls(
            shape=trajectory.values.shape,
            channels=trajectory.channels,
            coordinate_units=tuple(
                trajectory.coordinate_units.get(axis) for axis in ("time", "x", "y")
            ),
            static_channels=trajectory.static_channels,
        )


class _TrajectoryDataset(Dataset):
    """Return a trajectory's initial context and remaining target frames."""

    def __init__(self, trajectories, history, static_fields=None):
        self.trajectories = trajectories
        self.history = history
        self.static_fields = static_fields

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, index):
        trajectory, static = self.get_trajectory(index)
        dynamic = trajectory[: self.history], trajectory[self.history :]
        if static is None:
            return dynamic
        return (*dynamic, static)

    def get_trajectory(self, index):
        static = None if self.static_fields is None else self.static_fields[index]
        return self.trajectories[index], static


class _OnDemandBatches(Dataset):
    """Read and validate one trajectory, returning only its tensor views."""

    def __init__(self, trajectories, layout, role):
        self.trajectories = trajectories
        self.layout = layout
        self.role = role
        self.history = trajectories.task.history

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, index):
        values, static = self.get_trajectory(index)
        dynamic = values[: self.history], values[self.history :]
        return dynamic if static is None else (*dynamic, static)

    def get_trajectory(self, index):
        """Read, validate and expose one source's dynamic and static tensors."""
        trajectory = self.trajectories[index]
        label = f"{self.role} record {trajectory.ref.record_id!r}"
        if trajectory.values.shape != self.layout.shape:
            raise ValueError(f"{label} shape does not match the trajectory layout")
        if trajectory.channels != self.layout.channels:
            raise ValueError(f"{label} channels do not match the trajectory layout")
        units = tuple(
            trajectory.coordinate_units.get(axis) for axis in ("time", "x", "y")
        )
        if units != self.layout.coordinate_units:
            raise ValueError(
                f"{label} coordinate units do not match the trajectory layout"
            )
        if trajectory.static_channels != self.layout.static_channels:
            raise ValueError(
                f"{label} static channels do not match the trajectory layout"
            )
        static_shape = (*self.layout.shape[1:3], len(self.layout.static_channels))
        if trajectory.static_values.shape != static_shape:
            raise ValueError(
                f"{label} static shape does not match the trajectory layout"
            )
        values = torch.from_numpy(trajectory.values)
        if not self.layout.static_channels:
            return values, None
        return values, torch.from_numpy(trajectory.static_values)


class _PaddedEvaluation(Dataset):
    """Attach sampler validity to held-out samples without changing membership."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, assignment):
        index, valid = assignment
        return {"data": self.dataset[index], "valid": valid}


class _EvaluationSampler(DistributedSampler):
    """Mark only original global positions as contributors to evaluation."""

    def __iter__(self):
        for local_position, index in enumerate(super().__iter__()):
            position = self.rank + local_position * self.num_replicas
            yield index, position < len(self.dataset)


def _integer(value, name, minimum):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_role_separation(records, groups):
    """Check different roles for shared record IDs or scientific groups."""
    for left, right in combinations(("train", "val", "test"), 2):
        if records[left] & records[right]:
            raise ValueError(f"record IDs overlap between {left} and {right}")
        if groups[left] & groups[right]:
            raise ValueError(f"group IDs overlap between {left} and {right}")


def validate_case_data(case, *, world_size=1):
    """Check eager role layouts and separation without constructing loaders.

    world_size must be a positive integer. Role sizes may differ from its
    multiples; loaders pad rank execution without changing saved membership.
    This function neither copies nor scans values.
    """
    _integer(world_size, "world_size", 1)
    if not isinstance(case, CaseData):
        raise TypeError("case must be a CaseData")
    _integer(case.history, "case.history", 1)
    roles = ("train", "val", "test")
    seen_records, seen_groups = {}, {}
    expected_shape = None
    expected_static_channels = None
    for name in roles:
        role = getattr(case, name)
        values = role.trajectories
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"{name} trajectories must be a tensor")
        if values.ndim != 5 or any(size == 0 for size in values.shape):
            raise ValueError(f"{name} trajectories must have five nonempty axes")
        if values.dtype != torch.float32:
            raise TypeError(f"{name} trajectories must have float32 dtype")
        if case.history >= values.shape[1]:
            raise ValueError("case.history must leave at least one target frame")
        if expected_shape is None:
            expected_shape = values.shape[1:]
        elif values.shape[1:] != expected_shape:
            raise ValueError(
                "train, val and test trajectories must have matching shapes"
            )
        count = len(values)
        static = role.static_fields
        static_channels = 0
        if static is not None:
            if not isinstance(static, torch.Tensor):
                raise TypeError(f"{name} static fields must be a tensor or None")
            if static.dtype != torch.float32:
                raise TypeError(f"{name} static fields must have float32 dtype")
            if (
                static.ndim != 4
                or static.shape[:3] != (count, *values.shape[2:4])
                or static.shape[-1] == 0
            ):
                raise ValueError(
                    f"{name} static fields must match trajectory count and spatial grid "
                    "with at least one channel"
                )
            static_channels = static.shape[-1]
        if expected_static_channels is None:
            expected_static_channels = static_channels
        elif static_channels != expected_static_channels:
            raise ValueError(
                "train, val and test static fields must have matching channel counts"
            )
        if any(
            len(ids) != count
            for ids in (role.record_ids, role.group_ids, role.source_ids)
        ):
            raise ValueError(f"{name} identities must match its trajectory count")
        records = set(role.record_ids)
        if len(records) != count:
            raise ValueError(f"{name} record IDs must be unique")
        seen_records[name] = records
        seen_groups[name] = set(role.group_ids)
    _check_role_separation(seen_records, seen_groups)


def _check_trajectory_roles(roles, layout):
    """Validate declared lazy roles and their common task without reading values."""
    if not isinstance(layout, TrajectoryLayout):
        raise TypeError("layout must be a TrajectoryLayout")
    records, groups = {}, {}
    for name, dataset in roles.items():
        if not isinstance(dataset, TrajectoryDataset):
            raise TypeError(f"{name} must be a TrajectoryDataset")
        if dataset.task != roles["train"].task:
            raise ValueError(f"{name} task must match the training task")
        records[name] = {ref.record_id for ref in dataset.references}
        groups[name] = {ref.group_id for ref in dataset.references}
    _check_role_separation(records, groups)
    task = roles["train"].task
    if layout.shape[0] != task.frames:
        raise ValueError("layout time frames must match task.frames")
    fields = []
    for channel in layout.channels:
        if not fields or fields[-1] != channel.field_name:
            fields.append(channel.field_name)
    if tuple(fields) != task.fields:
        raise ValueError("layout field order must match task.fields")
    static_fields = []
    for channel in layout.static_channels:
        if not static_fields or static_fields[-1] != channel.field_name:
            static_fields.append(channel.field_name)
    if tuple(static_fields) != task.static_fields:
        raise ValueError("layout static field order must match task.static_fields")


def _loader_options(
    batch_size,
    workers,
    seed,
    world_size,
    rank,
    pin_memory,
    persistent_workers,
    prefetch_factor,
    multiprocessing_context,
):
    """Validate execution controls and pass multiprocessing options only to workers."""
    _integer(batch_size, "batch_size", 1)
    _integer(workers, "workers", 0)
    _integer(seed, "seed", 0)
    _integer(world_size, "world_size", 1)
    _integer(rank, "rank", 0)
    if rank >= world_size:
        raise ValueError("rank must be less than world_size")
    if not isinstance(pin_memory, bool):
        raise TypeError("pin_memory must be a boolean")
    if persistent_workers is None:
        persistent_workers = workers > 0
    if not isinstance(persistent_workers, bool):
        raise TypeError("persistent_workers must be a boolean or None")
    if persistent_workers and workers == 0:
        raise ValueError("persistent_workers requires workers > 0")
    _integer(prefetch_factor, "prefetch_factor", 1)
    if multiprocessing_context is not None:
        if not isinstance(multiprocessing_context, str):
            raise TypeError(
                "multiprocessing_context must be a start-method name or None"
            )
        if multiprocessing_context not in multiprocessing.get_all_start_methods():
            raise ValueError(
                f"unavailable multiprocessing_context: {multiprocessing_context!r}"
            )
        if workers == 0:
            raise ValueError("multiprocessing_context requires workers > 0")
    options = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
    }
    if workers:
        options["prefetch_factor"] = prefetch_factor
        if multiprocessing_context is not None:
            options["multiprocessing_context"] = multiprocessing_context
    return options


def _check_worker_serialization(datasets, options):
    """Fail before starting spawn/forkserver workers with an incompatible reader."""
    if options["num_workers"] == 0:
        return
    context = options.get("multiprocessing_context")
    if context is None:
        context = (
            multiprocessing.get_start_method(allow_none=True)
            or multiprocessing.get_all_start_methods()[0]
        )
    if context == "fork":
        return
    for role, dataset in datasets.items():
        try:
            pickle.dumps(dataset, protocol=pickle.HIGHEST_PROTOCOL)
        except (TypeError, AttributeError, pickle.PicklingError) as error:
            raise TypeError(
                f"{role} trajectory reader cannot be serialized for {context!r} workers; "
                "use workers=0 or a picklable record reader"
            ) from error


def _loader(dataset, options, seed, world_size, rank, shuffle):
    if isinstance(dataset, TrainingWindows):
        sampler_type = TrajectoryWindowSampler
    elif isinstance(dataset, _PaddedEvaluation):
        sampler_type = _EvaluationSampler
    else:
        sampler_type = DistributedSampler
    sampler = sampler_type(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
        drop_last=False,
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        sampler=sampler,
        drop_last=False,
        generator=generator,
        **options,
    )


@dataclass(frozen=True)
class BatchLoaders:
    """Loaders for one rank; batch_size is per rank."""

    train: DataLoader
    val: DataLoader
    test: DataLoader

    def set_epoch(self, epoch):
        """Set the zero-based epoch used for the training permutation."""
        _integer(epoch, "epoch", 0)
        self.train.sampler.set_epoch(epoch)


def _role_loaders(datasets, options, seed, world_size, rank):
    """Pad rank execution, marking held-out repeats for zero metric weight."""
    loaders = {}
    for role, dataset in datasets.items():
        if role != "train" and len(dataset) % world_size:
            dataset = _PaddedEvaluation(dataset)
        loaders[role] = _loader(
            dataset, options, seed, world_size, rank, shuffle=role == "train"
        )
    return BatchLoaders(**loaders)


def _training_windows(dataset, frames, history, rollout_steps, window_stride, *, lazy):
    """Resolve a forecast horizon and index every complete training window."""
    if rollout_steps is None:
        rollout_steps = frames - history
    _integer(rollout_steps, "rollout_steps", 1)
    _integer(window_stride, "window_stride", 1)
    if history + rollout_steps > frames:
        raise ValueError("rollout_steps must fit after history within selected frames")
    starts = range(0, frames - history - rollout_steps + 1, window_stride)
    return TrainingWindows(
        dataset,
        history,
        rollout_steps,
        starts,
        cache_trajectory=lazy and len(starts) > 1,
    )


def make_loaders(
    case,
    *,
    batch_size,
    workers,
    seed,
    world_size=1,
    rank=0,
    pin_memory=False,
    persistent_workers=None,
    prefetch_factor=1,
    multiprocessing_context=None,
    rollout_steps=None,
    window_stride=1,
):
    """Build role-separated loaders from an eager CaseData trajectory tensor.

    Each batch is (context, targets), with shape (batch, time, x, y, channel).
    When roles supply static fields, batches add a third tensor with shape
    (batch, x, y, static_channel). Static inputs are not repeated through time.
    Training uses starts 0, window_stride, ... while history+rollout_steps fits
    within the selected trajectory. None uses all frames after history, giving
    one window. Trajectories and their starts are shuffled once per epoch; call
    loaders.set_epoch(epoch) before iterating. Validation and test retain their
    ordered initial history and all remaining targets. The seed determines
    permutations independently of the global PyTorch random state.

    batch_size counts windows per rank. Distributed training repeats the seeded
    order's first windows to give each rank ceil(window_count/world_size) samples.
    No original window is dropped. Uneven validation/test roles similarly pad
    to equal rank lengths, returning {"data": (context, targets[, static_fields]),
    "valid": bool[batch]}. Only original assignments have valid=True; consumers
    must exclude repeats from metric sums and counts. Divisible roles retain
    ordinary tensor tuples. A final partial batch is retained. Each rank must
    use the same seed and epoch. Windows are views; the dataset is not expanded.

    Workers persist across epochs by default when workers>0; pass False to
    release them after each iteration. Prefetch one batch per worker by default,
    or set a positive prefetch_factor; it has no effect with workers=0. Set
    pin_memory=True for a consumer that uses pinned host memory for transfers.
    No device is probed. multiprocessing_context optionally names a supported
    start method; the platform default is otherwise retained.
    """
    options = _loader_options(
        batch_size,
        workers,
        seed,
        world_size,
        rank,
        pin_memory,
        persistent_workers,
        prefetch_factor,
        multiprocessing_context,
    )
    validate_case_data(case)
    datasets = {}
    for role in ("train", "val", "test"):
        data = getattr(case, role)
        datasets[role] = _TrajectoryDataset(
            data.trajectories, case.history, data.static_fields
        )
    datasets["train"] = _training_windows(
        datasets["train"],
        case.train.trajectories.shape[1],
        case.history,
        rollout_steps,
        window_stride,
        lazy=False,
    )
    return _role_loaders(datasets, options, seed, world_size, rank)


def make_trajectory_loaders(
    *,
    train,
    val,
    test,
    layout,
    batch_size,
    workers,
    seed,
    world_size=1,
    rank=0,
    pin_memory=False,
    persistent_workers=None,
    prefetch_factor=1,
    multiprocessing_context=None,
    rollout_steps=None,
    window_stride=1,
):
    """Batch explicit on-demand roles without reading records during construction.

    Train, val and test are TrajectoryDataset objects using the same forecast
    task and disjoint record/group membership. Supply a TrajectoryLayout derived
    from known metadata or an explicitly read training example. No data are read
    here to infer it, fit statistics or validate other records in advance. Each
    accessed trajectory must match its shape, channel meaning and coordinate
    units, even across different batches or roles. Timestamps and spatial
    coordinate values may differ; this function does not resample them.

    Each training sample returns float32 CPU tensor views of a sliding window
    (context, targets), adding a third (x, y, static_channel) tensor when
    static fields are selected. Static channel order and grid shape are checked
    without scanning values again. torch.from_numpy shares the adapter-owned storage;
    the DataLoader then collates samples into batches. Only tensors cross worker
    result queues. Source metadata stays available through the original dataset.
    A model batch reads each source at most once. With several starts, each worker
    retains its most recent adapted trajectory between batches. Source data must
    remain immutable while these loaders are in use; there is no expanded-window
    cache. The default single-window task retains no source arrays between batches.

    Ordering, distributed padding and execution controls match make_loaders.
    Padded held-out batches carry the same data/valid mapping; only valid samples
    contribute to metrics. Padding never changes the original role references.
    Prefetch defaults to one batch per worker and workers persist across epochs
    unless disabled. Prefetching can read ahead of the batches already consumed;
    memory includes each worker's most recent complete source trajectory, sources
    needed for the current batch and queued model batches.

    Spawn/forkserver require picklable readers and are checked before workers
    start. WellCollection.read serializes its source configuration and fixed
    file index; each worker opens HDF5 files on demand. Mappings of Datum Records
    still contain immutable mappings that do not pickle. No start method is
    forced.
    rollout_steps and window_stride affect training only, as in make_loaders.
    Validation and test each retain one fixed full forecast per trajectory.
    """
    options = _loader_options(
        batch_size,
        workers,
        seed,
        world_size,
        rank,
        pin_memory,
        persistent_workers,
        prefetch_factor,
        multiprocessing_context,
    )
    roles = {"train": train, "val": val, "test": test}
    _check_trajectory_roles(roles, layout)
    datasets = {
        role: _OnDemandBatches(dataset, layout, role) for role, dataset in roles.items()
    }
    datasets["train"] = _training_windows(
        datasets["train"],
        layout.shape[0],
        train.task.history,
        rollout_steps,
        window_stride,
        lazy=True,
    )
    _check_worker_serialization(datasets, options)
    return _role_loaders(datasets, options, seed, world_size, rank)
