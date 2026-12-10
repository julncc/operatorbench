"""Batch saved trajectory roles for autoregressive training and evaluation."""

from dataclasses import dataclass
from itertools import combinations

import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from .data import CaseData


class _TrajectoryDataset(Dataset):
    """Return a trajectory's initial context and remaining target frames."""

    def __init__(self, trajectories, history):
        self.trajectories = trajectories
        self.history = history

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, index):
        trajectory = self.trajectories[index]
        return trajectory[: self.history], trajectory[self.history :]


def _integer(value, name, minimum):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_case(case, world_size):
    """Check role shapes, identities and separation before making samplers."""
    if not isinstance(case, CaseData):
        raise TypeError("case must be a CaseData")
    _integer(case.history, "case.history", 1)
    roles = ("train", "val", "test")
    seen_records, seen_groups = {}, {}
    expected_shape = None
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
        if count % world_size:
            raise ValueError(
                f"{name} has {count} trajectories, not divisible by world_size {world_size}; "
                "choose a compatible split or device count"
            )
    for left, right in combinations(roles, 2):
        if seen_records[left] & seen_records[right]:
            raise ValueError(f"record IDs overlap between {left} and {right}")
        if seen_groups[left] & seen_groups[right]:
            raise ValueError(f"group IDs overlap between {left} and {right}")


def _loader(role, history, batch_size, workers, seed, world_size, rank, shuffle):
    dataset = _TrajectoryDataset(role.trajectories, history)
    sampler = DistributedSampler(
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
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        drop_last=False,
        generator=generator,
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


def make_loaders(case, *, batch_size, workers, seed, world_size=1, rank=0):
    """Build role-separated loaders using whole trajectories as samples.

    Each batch is (context, targets), with shape (batch, time, x, y, channel).
    Training is shuffled once per epoch; call loaders.set_epoch(epoch) before
    iterating. Validation and test are ordered. The seed determines training
    permutations independently of the global PyTorch random state.

    batch_size is per rank. For multiple ranks, every role must have a trajectory
    count divisible by world_size. No sampler pads or drops trajectories; a last
    partial batch is retained. Each rank must use the same seed and epoch.
    """
    _integer(batch_size, "batch_size", 1)
    _integer(workers, "workers", 0)
    _integer(seed, "seed", 0)
    _integer(world_size, "world_size", 1)
    _integer(rank, "rank", 0)
    if rank >= world_size:
        raise ValueError("rank must be less than world_size")
    _check_case(case, world_size)
    return BatchLoaders(
        train=_loader(
            case.train, case.history, batch_size, workers, seed, world_size, rank, True
        ),
        val=_loader(
            case.val, case.history, batch_size, workers, seed, world_size, rank, False
        ),
        test=_loader(
            case.test, case.history, batch_size, workers, seed, world_size, rank, False
        ),
    )
