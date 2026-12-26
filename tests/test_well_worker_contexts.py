"""Exercise native Well loading through actual serialized worker processes."""

import multiprocessing
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from operatorbench.training.rollout_training import TrajectoryData
from operatorbench.training.transport_pretraining import PretrainingData

from test_lazy_batches import SpecReader, loaders, roles
from test_well_pretraining import DATASETS, native_case

CONTEXTS = tuple(
    context
    for context in ("spawn", "forkserver")
    if context in multiprocessing.get_all_start_methods()
)


def worker_options(context):
    """Use one finite-lifetime worker, or the corresponding in-process path."""
    return {
        "workers": 0 if context is None else 1,
        "persistent_workers": False,
        "prefetch_factor": 1,
        "multiprocessing_context": context,
    }


def joint_data(case, context=None):
    """Build two-step joint windows without shortening held-out forecasts."""
    data = TrajectoryData(
        case,
        batch_size=3,
        seed=17,
        rollout_steps=2,
        window_stride=1,
        **worker_options(context),
    )
    data.trainer = SimpleNamespace(world_size=1, global_rank=0)
    data.setup("fit")
    return data


def transport_data(case, context=None):
    """Build the actual one-step transport loader with the same worker controls."""
    data = PretrainingData(case, batch_size=3, seed=17, **worker_options(context))
    data.trainer = SimpleNamespace(world_size=1, global_rank=0)
    data.setup("fit")
    return data


def collect_samples(loader):
    """Fully consume bounded worker I/O and always shut down spawned processes."""
    if loader.num_workers:
        loader.timeout = 30
    iterator = None
    try:
        iterator = iter(loader)
        batches = list(iterator)
    finally:
        if iterator is not None and loader.num_workers:
            iterator._shutdown_workers()
    return tuple(
        torch.cat([batch[index] for batch in batches])
        for index in range(len(batches[0]))
    )


def expected_windows(case, order, *, rollout_steps):
    """Slice native training tensors independently at each declared sampler index."""
    windows_per_trajectory = case.layout.shape[0] - case.history - rollout_steps + 1
    contexts, targets, masks = [], [], []
    for index in order:
        trajectory_index, start = divmod(index, windows_per_trajectory)
        values, static = case.trajectory("train", trajectory_index)
        target_start = start + case.history
        contexts.append(values[start:target_start])
        targets.append(values[target_start : target_start + rollout_steps])
        if static is not None:
            masks.append(static)
    expected = torch.stack(contexts), torch.stack(targets)
    return expected if not masks else (*expected, torch.stack(masks))


@unittest.skipUnless(CONTEXTS, "spawn and forkserver are unavailable on this platform")
class WellWorkerContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="well-worker-contexts-")
        cls.addClassCleanup(temporary.cleanup)
        cls.cases = {
            dataset: native_case(Path(temporary.name) / dataset, dataset)
            for dataset in DATASETS
        }

    def assert_samples_equal(self, actual, expected):
        """Compare dynamic windows and any static geometry with exact tensor equality."""
        self.assertEqual(len(actual), len(expected))
        for values, reference in zip(actual, expected):
            torch.testing.assert_close(values, reference, rtol=0, atol=0)

    def test_serialized_workers_preserve_native_joint_training_windows(self):
        """This test aims to verify that native joint windows survive actual spawn and forkserver workers.

        Test ID: WWC01
        Given: Both native datasets, two five-frame training trajectories, history two and rollout two.
        When: Iterate seeded training windows in each available serialized context and with workers zero.
        Expect: All four windows and optional static masks exactly match direct native slices and serial batches.
        Why: Pickle success alone does not establish worker HDF5 reads or preservation of window/channel order.
        """
        for dataset, case in self.cases.items():
            serial = joint_data(case).train_dataloader()
            expected = expected_windows(case, list(serial.sampler), rollout_steps=2)
            self.assert_samples_equal(collect_samples(serial), expected)
            for context in CONTEXTS:
                with self.subTest(dataset=dataset, context=context):
                    loader = joint_data(case, context).train_dataloader()
                    self.assert_samples_equal(collect_samples(loader), expected)

    def test_serialized_workers_preserve_complete_official_heldout_trajectories(self):
        """This test aims to verify that serialized Well workers retain exact official held-out forecasts.

        Test ID: WWC02
        Given: Native valid/test roles with distinct amplitudes and Helmholtz's binary static mask.
        When: Read each complete held-out role through spawn/forkserver and zero-worker data modules.
        Expect: Exactly two histories, three-frame targets and optional masks equal the declared native records.
        Why: Training windows and process serialization must not resplit, reorder or shorten held-out data.
        """
        for dataset, case in self.cases.items():
            serial = joint_data(case)
            for role in ("val", "test"):
                trajectories = [
                    case.trajectory(role, index)
                    for index in range(case.role_count(role))
                ]
                expected = (
                    torch.stack([values[: case.history] for values, _ in trajectories]),
                    torch.stack([values[case.history :] for values, _ in trajectories]),
                )
                if trajectories[0][1] is not None:
                    expected = (
                        *expected,
                        torch.stack([static for _, static in trajectories]),
                    )
                self.assert_samples_equal(
                    collect_samples(getattr(serial, f"{role}_dataloader")()), expected
                )
                for context in CONTEXTS:
                    with self.subTest(dataset=dataset, role=role, context=context):
                        data = joint_data(case, context)
                        self.assert_samples_equal(
                            collect_samples(getattr(data, f"{role}_dataloader")()),
                            expected,
                        )

    def test_serialized_workers_preserve_all_native_one_step_pretraining_windows(self):
        """This test aims to verify that PretrainingData reads native one-step windows in serialized workers.

        Test ID: WWC03
        Given: Both native datasets with three valid one-step starts per training trajectory.
        When: Iterate the real transport data module with each available serialized context and workers zero.
        Expect: All six histories, one-frame targets and optional masks equal training-only native slices.
        Why: Enabling safe worker startup must apply to transport pretraining as well as joint training.
        """
        for dataset, case in self.cases.items():
            serial = transport_data(case).train_dataloader()
            expected = expected_windows(case, list(serial.sampler), rollout_steps=1)
            self.assert_samples_equal(collect_samples(serial), expected)
            for context in CONTEXTS:
                with self.subTest(dataset=dataset, context=context):
                    loader = transport_data(case, context).train_dataloader()
                    self.assert_samples_equal(collect_samples(loader), expected)

    def test_immutable_record_mapping_still_fails_serialized_worker_preflight(self):
        """This test aims to verify that serialized worker preflight still rejects immutable Record mappings.

        Test ID: WWC04
        Given: An in-memory mapping whose real Datum Records contain non-picklable immutable metadata.
        When: Construct lazy loaders with a bound mapping reader and spawn or forkserver.
        Expect: A serialization TypeError before creating or iterating any worker.
        Why: Well-specific serialization must not silently force fork or bypass checks for other readers.
        """
        records = {
            f"record-{index}": SpecReader()(f"record-{index}") for index in range(9)
        }
        datasets, _ = roles(records.__getitem__)
        for context in CONTEXTS:
            with (
                self.subTest(context=context),
                self.assertRaisesRegex(TypeError, "(?i)pickl|serializ"),
            ):
                loaders(datasets, workers=1, multiprocessing_context=context)


if __name__ == "__main__":
    unittest.main()
