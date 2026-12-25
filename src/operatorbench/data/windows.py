"""Index training windows without expanding trajectory arrays in memory.

Samples retain their source trajectory and window-start identities. The sampler
shuffles whole trajectory blocks, then their starts, so adjacent model batches
can reuse a source read. A lazy worker may retain only its most recently read
trajectory; source arrays are therefore assumed immutable during loader use.
"""

import torch
from torch.utils.data import Dataset, DistributedSampler


class TrainingWindows(Dataset):
    """View history/target windows of already separated training trajectories.

    ``trajectories.get_trajectory(index)`` returns dynamic values and optional
    static conditioning tensors. Starts is an unmaterialized range. Batched
    fetching reads each distinct trajectory at most once within a model batch.
    With cache_trajectory=True, one complete dynamic/static tensor pair also
    survives between batches in each worker. No expanded windows are retained.
    """

    def __init__(
        self,
        trajectories,
        history,
        rollout_steps,
        starts,
        *,
        cache_trajectory=False,
    ):
        self.trajectories = trajectories
        self.history = history
        self.rollout_steps = rollout_steps
        self.starts = starts
        self.cache_trajectory = cache_trajectory
        self._cached_index = None
        self._cached_values = None

    def __len__(self):
        return len(self.trajectories) * len(self.starts)

    def _trajectory(self, index):
        if self.cache_trajectory and index == self._cached_index:
            return self._cached_values
        values = self.trajectories.get_trajectory(index)
        if self.cache_trajectory:
            self._cached_index = index
            self._cached_values = values
        return values

    def _sample(self, values, window_index):
        dynamic, static = values
        start = self.starts[window_index]
        target_start = start + self.history
        result = (
            dynamic[start:target_start],
            dynamic[target_start : target_start + self.rollout_steps],
        )
        return result if static is None else (*result, static)

    def __getitem__(self, index):
        trajectory_index, window_index = divmod(index, len(self.starts))
        return self._sample(self._trajectory(trajectory_index), window_index)

    def __getitems__(self, indices):
        """Gather a batch while sharing each requested source's tensor storage."""
        trajectories = {}
        samples = []
        for index in indices:
            trajectory_index, window_index = divmod(index, len(self.starts))
            if trajectory_index not in trajectories:
                trajectories[trajectory_index] = self._trajectory(trajectory_index)
            samples.append(self._sample(trajectories[trajectory_index], window_index))
        return samples


class TrajectoryWindowSampler(DistributedSampler):
    """Shuffle trajectory blocks and starts with exact, equal rank coverage.

    Rank sharding strides through a common seeded order. Construction requires
    the dataset length to divide the rank count; no windows are padded or lost.
    Permutation storage is bounded by trajectory count plus starts per trajectory,
    rather than the product. A single start uses ordinary DistributedSampler
    ordering, preserving the full-trajectory training default.
    """

    def __iter__(self):
        window_count = len(self.dataset.starts)
        if window_count == 1:
            yield from super().__iter__()
            return
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        trajectory_count = len(self.dataset.trajectories)
        trajectories = (
            torch.randperm(trajectory_count, generator=generator).tolist()
            if self.shuffle
            else range(trajectory_count)
        )
        position = 0
        for trajectory in trajectories:
            starts = (
                torch.randperm(window_count, generator=generator).tolist()
                if self.shuffle
                else range(window_count)
            )
            for window in starts:
                if position % self.num_replicas == self.rank:
                    yield trajectory * window_count + window
                position += 1
