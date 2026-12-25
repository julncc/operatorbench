"""Check sliding forecasts, bounded source reads and exact distributed coverage."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from operatorbench.data.batches import make_loaders, make_trajectory_loaders
from operatorbench.data.containers import CaseData, RoleData

from test_lazy_batches import SpecReader, layout, roles, task
from test_static_data import roles as static_roles


class LoggedReader(SpecReader):
    """Write each worker read to a file without a shared process service."""

    def __init__(self, log_path):
        super().__init__({f"record-{i}": {"shape": (100, 2, 3)} for i in range(3)})
        self.log_path = log_path

    def __call__(self, record_id):
        with open(self.log_path, "a", encoding="utf-8") as stream:
            stream.write(record_id + "\n")
        return super().__call__(record_id)


def eager_case(*, frames=100, history=10, counts=(1, 1, 1), static=False):
    """Encode record and frame independently in a small eager case."""
    result = {}
    first = 0
    for name, count in zip(("train", "val", "test"), counts):
        numbers = torch.arange(first, first + count, dtype=torch.float32)
        times = torch.arange(frames, dtype=torch.float32)
        values = numbers[:, None, None, None, None] * 1000
        values = values + times[None, :, None, None, None]
        names = tuple(f"record-{number}" for number in range(first, first + count))
        conditioning = numbers.reshape(count, 1, 1, 1) + 7 if static else None
        result[name] = RoleData(
            values, names, names, ("fixture",) * count, conditioning
        )
        first += count
    return CaseData(
        "fixture",
        Path("fixture"),
        0,
        **result,
        times=np.arange(frames),
        history=history,
    )


def eager_loaders(case=None, **changes):
    options = dict(batch_size=7, workers=0, seed=17, rollout_steps=10)
    options.update(changes)
    return make_loaders(eager_case() if case is None else case, **options)


def lazy_loaders(*, frames=100, history=10, counts=(1, 1, 1), **changes):
    specs = {
        f"record-{index}": {"shape": (frames, 2, 3)} for index in range(sum(counts))
    }
    datasets, reader = roles(
        SpecReader(specs),
        counts=counts,
        forecast=task(frames=frames, history=history),
    )
    options = dict(
        layout=layout(shape=(frames, 2, 3, 1)),
        batch_size=7,
        workers=0,
        seed=17,
        rollout_steps=10,
    )
    options.update(changes)
    return make_trajectory_loaders(**datasets, **options), reader


def starts(loader):
    return [float(value) for batch in loader for value in batch[0][:, 0, 0, 0, 0]]


class WindowTests(unittest.TestCase):
    def test_hundred_frames_produce_eighty_one_ten_step_windows(self):
        """This test aims to verify that sliding forecasts include every complete start.

        Test ID: SW01
        Given: One trajectory stores frames 0 through 99 with history 10 and rollout 10.
        When: Iterate its training windows.
        Expect: Exactly 81 starts, each context s..s+9 followed by targets s+10..s+19.
        Why: Both history and targets consume frames and the last complete start is 80.
        """
        result = eager_loaders(batch_size=81)
        context, targets = next(iter(result.train))
        self.assertEqual(len(result.train.dataset), 81)
        self.assertCountEqual(context[:, 0, 0, 0, 0].tolist(), range(81))
        for source, forecast in zip(context, targets):
            first = int(source[0, 0, 0, 0])
            self.assertEqual(
                source[:, 0, 0, 0].tolist(), list(range(first, first + 10))
            )
            self.assertEqual(
                forecast[:, 0, 0, 0].tolist(), list(range(first + 10, first + 20))
            )

    def test_stride_selects_only_its_declared_start_positions(self):
        """This test aims to verify that window_stride spaces complete forecast starts.

        Test ID: SW02
        Given: One hundred frames, ten history and target frames, and stride 30.
        When: Iterate the training role.
        Expect: Starts are exactly 0, 30 and 60; off-stride start 80 is not added.
        Why: Stride defines exposure without inventing a special final window.
        """
        self.assertCountEqual(
            starts(eager_loaders(window_stride=30).train), [0, 30, 60]
        )

    def test_last_partial_model_batch_is_retained(self):
        """This test aims to verify that batch_size counts forecast windows.

        Test ID: SW03
        Given: Eighty-one windows and batch size seven.
        When: Inspect loader length and consume an epoch.
        Expect: Twelve model batches contain eleven groups of seven and a final four.
        Why: Training step counts must reflect the real samples without dropping a remainder.
        """
        loader = eager_loaders().train
        self.assertEqual(len(loader), 12)
        self.assertEqual([len(batch[0]) for batch in loader], [7] * 11 + [4])

    def test_validation_and_test_keep_their_full_fixed_forecast(self):
        """This test aims to verify that sliding windows affect training membership only.

        Test ID: SW04
        Given: Three separate hundred-frame trajectories and ten-step training forecasts.
        When: Consume validation and test roles.
        Expect: Each has one sample, history 0..9 and all ninety remaining targets.
        Why: Evaluation coverage and scientific split assignments must stay fixed.
        """
        result = eager_loaders()
        for role, offset in (("val", 1000), ("test", 2000)):
            with self.subTest(role=role):
                loader = getattr(result, role)
                context, target = next(iter(loader))
                self.assertEqual(len(loader.dataset), 1)
                self.assertEqual(
                    context[0, :, 0, 0, 0].tolist(), list(range(offset, offset + 10))
                )
                self.assertEqual(
                    target[0, :, 0, 0, 0].tolist(),
                    list(range(offset + 10, offset + 100)),
                )

    def test_omitting_horizon_keeps_one_full_forecast(self):
        """This test aims to verify that rollout_steps=None preserves full-trajectory training.

        Test ID: SW05
        Given: A hundred selected frames and ten history frames.
        When: Build training with no explicit rollout horizon.
        Expect: One sample has ninety forecast targets.
        Why: Existing experiment configurations must retain their training interval.
        """
        loader = eager_loaders(rollout_steps=None).train
        self.assertEqual(len(loader.dataset), 1)
        self.assertEqual(next(iter(loader))[1].shape[1], 90)

    def test_windows_are_views_of_eager_trajectory_storage(self):
        """This test aims to verify that indexing eager windows avoids dataset expansion.

        Test ID: SW06
        Given: A caller-owned hundred-frame training tensor.
        When: Access the final training window before batch collation.
        Expect: Context storage starts at source frame 80 and targets at frame 90.
        Why: Overlapping windows must not multiply retained source-array memory.
        """
        case = eager_case()
        context, target = eager_loaders(case).train.dataset[80]
        self.assertEqual(context.data_ptr(), case.train.trajectories[0, 80:].data_ptr())
        self.assertEqual(target.data_ptr(), case.train.trajectories[0, 90:].data_ptr())

    def test_static_inputs_follow_each_eager_window_without_time_repetition(self):
        """This test aims to verify that every window keeps its trajectory's static input.

        Test ID: SW07
        Given: Two source trajectories have distinct constant conditioning values.
        When: Iterate all their training windows.
        Expect: Each Bx1x1x1 static tensor identifies the source of its context.
        Why: Conditioning must neither shift with time nor become a forecast target.
        """
        result = eager_loaders(eager_case(counts=(2, 1, 1), static=True))
        for context, targets, static in result.train:
            self.assertEqual(static.shape, (len(context), 1, 1, 1))
            torch.testing.assert_close(
                static[:, 0, 0, 0], torch.floor(context[:, 0, 0, 0, 0] / 1000) + 7
            )
            self.assertEqual(targets.shape[1], 10)

    def test_nonpositive_and_noninteger_horizons_are_rejected(self):
        """This test aims to verify that training horizons require positive Python integers.

        Test ID: SW08
        Given: Zero, negative, boolean, fractional and NumPy-integer horizons.
        When: Construct loaders with each horizon.
        Expect: TypeError or ValueError names rollout_steps.
        Why: Forecast lengths need exact nonempty frame counts.
        """
        for value in (0, -1, True, 1.5, np.int64(10)):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "rollout_steps"),
            ):
                eager_loaders(rollout_steps=value)

    def test_horizon_must_fit_after_history(self):
        """This test aims to verify that every declared horizon fits its selected observations.

        Test ID: SW09
        Given: A hundred frames, ten history frames and 91 forecast steps.
        When: Construct loaders.
        Expect: ValueError explains that rollout_steps must fit after history.
        Why: A partial target must never silently shorten the requested training task.
        """
        with self.assertRaisesRegex(ValueError, "rollout_steps must fit after history"):
            eager_loaders(rollout_steps=91)

    def test_stride_requires_a_positive_python_integer(self):
        """This test aims to verify that sliding stride requires a positive exact frame count.

        Test ID: SW10
        Given: Zero, negative, boolean, fractional and NumPy-integer strides.
        When: Construct loaders with each stride.
        Expect: TypeError or ValueError names window_stride.
        Why: Invalid strides cannot define an unambiguous ordered set of starts.
        """
        for value in (0, -1, True, 1.5, np.int64(2)):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "window_stride"),
            ):
                eager_loaders(window_stride=value)


class LazyWindowTests(unittest.TestCase):
    def test_window_setup_performs_no_source_reads(self):
        """This test aims to verify that lazy window indexing uses declared metadata only.

        Test ID: SW11
        Given: A lazy trajectory reader and known hundred-frame layout.
        When: Build loaders and inspect training dataset and batch counts.
        Expect: Eighty-one windows, twelve batches and no reader calls.
        Why: Dataset construction must not scan large external collections.
        """
        result, reader = lazy_loaders()
        self.assertEqual((len(result.train.dataset), len(result.train)), (81, 12))
        self.assertEqual(reader.calls, [])

    def test_one_batch_reads_each_source_once(self):
        """This test aims to verify that lazy batched window fetching groups source reads.

        Test ID: SW12
        Given: Two hundred-frame sources provide 162 training windows in one batch.
        When: Consume that model batch.
        Expect: Each source is read once and all encoded source/start pairs appear.
        Why: Reading HDF5 once per overlapping window would dominate training cost.
        """
        result, reader = lazy_loaders(counts=(2, 1, 1), batch_size=162)
        context, targets = next(iter(result.train))
        self.assertCountEqual(reader.calls, ["record-0", "record-1"])
        observed = context[:, 0, 0, 0, 0].tolist()
        expected = [
            1000 * source + 100 * start for source in range(2) for start in range(81)
        ]
        self.assertCountEqual(observed, expected)
        self.assertEqual(targets.shape, (162, 10, 2, 3, 1))

    def test_consecutive_window_batches_reuse_one_recent_source(self):
        """This test aims to verify that lazy windows reuse a source between model batches.

        Test ID: SW13
        Given: One source has 81 windows spread across twelve batches with workers zero.
        When: Consume a whole epoch.
        Expect: All windows are emitted with exactly one source read.
        Why: A bounded recent-trajectory cache avoids repeating expensive HDF5 reads.
        """
        result, reader = lazy_loaders()
        self.assertEqual(sum(len(batch[0]) for batch in result.train), 81)
        self.assertEqual(reader.calls, ["record-0"])

    def test_cache_moves_forward_when_a_batch_crosses_sources(self):
        """This test aims to verify that mixed-source batches retain locality across batches.

        Test ID: SW14
        Given: Two sources each have 81 windows and model batches contain sixty windows.
        When: Consume three model batches, including one source transition.
        Expect: Both sources are read exactly once and 162 windows are retained.
        Why: Batch boundaries must not defeat reuse of the last trajectory tensor.
        """
        result, reader = lazy_loaders(counts=(2, 1, 1), batch_size=60)
        self.assertEqual([len(batch[0]) for batch in result.train], [60, 60, 42])
        self.assertCountEqual(reader.calls, ["record-0", "record-1"])

    def test_lazy_static_mask_is_reused_for_every_window(self):
        """This test aims to verify that batched lazy windows preserve static geometry.

        Test ID: SW15
        Given: One three-frame source declares a fixed two-by-three mask.
        When: Batch its two history-one and target-one windows.
        Expect: One source read supplies both unchanged masks and both target starts.
        Why: Static inputs belong to the trajectory and do not vary with window position.
        """
        datasets, reader, declared = static_roles()
        result = make_trajectory_loaders(
            **datasets,
            layout=declared,
            batch_size=2,
            workers=0,
            seed=17,
            rollout_steps=1,
        )
        context, target, static = next(iter(result.train))
        self.assertEqual(reader.call_count, 1)
        self.assertCountEqual(context[:, 0, 0, 0, 0].tolist(), [0, 6])
        self.assertCountEqual(target[:, 0, 0, 0, 0].tolist(), [6, 12])
        expected = torch.arange(6, dtype=torch.float32).reshape(2, 3, 1)
        torch.testing.assert_close(static, expected.expand(2, 2, 3, 1))

    def test_spawn_worker_reuses_one_source_across_window_batches(self):
        """This test aims to verify that window caching remains local to a real worker.

        Test ID: SW23
        Given: A picklable reader logs calls from one spawned loader worker.
        When: Consume 81 windows across twelve model batches and release the worker.
        Expect: Every start is covered and the worker logs exactly one source read.
        Why: Multiprocessing must retain efficient source reuse and return tensor batches.
        """
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "reads.txt"
            datasets, _ = roles(
                LoggedReader(str(log_path)),
                counts=(1, 1, 1),
                forecast=task(frames=100, history=10),
            )
            result = make_trajectory_loaders(
                **datasets,
                layout=layout(shape=(100, 2, 3, 1)),
                batch_size=7,
                workers=1,
                seed=17,
                rollout_steps=10,
                persistent_workers=False,
                multiprocessing_context="spawn",
            )
            self.assertCountEqual(
                starts(result.train), [100 * start for start in range(81)]
            )
            self.assertEqual(
                log_path.read_text(encoding="utf-8").splitlines(), ["record-0"]
            )


class WindowSamplerTests(unittest.TestCase):
    def test_epoch_order_is_reproducible_and_changes_between_epochs(self):
        """This test aims to verify that window permutations are seeded independently per epoch.

        Test ID: SW16
        Given: Two loaders share seed 17 and contain two trajectories with 81 starts each.
        When: Compare sampler orders at epochs zero and one.
        Expect: Orders agree within each epoch, change across epochs and cover all 162 IDs.
        Why: Reproducible training needs fresh ordering without omissions or duplicates.
        """
        first = eager_loaders(eager_case(counts=(2, 1, 1)))
        second = eager_loaders(eager_case(counts=(2, 1, 1)))
        zero = list(first.train.sampler)
        self.assertEqual(zero, list(second.train.sampler))
        first.set_epoch(1)
        second.set_epoch(1)
        one = list(first.train.sampler)
        self.assertEqual(one, list(second.train.sampler))
        self.assertNotEqual(zero, one)
        self.assertCountEqual(one, range(162))

    def test_shuffling_does_not_consume_global_torch_rng(self):
        """This test aims to verify that window sampling uses only local random generators.

        Test ID: SW17
        Given: A saved global Torch random state before loader construction.
        When: Construct and consume a windowed training epoch.
        Expect: The global random state remains unchanged.
        Why: Data order must not perturb model initialization or unrelated stochastic work.
        """
        torch.manual_seed(219)
        state = torch.random.get_rng_state()
        list(eager_loaders().train)
        torch.testing.assert_close(torch.random.get_rng_state(), state)

    def test_sampler_keeps_each_trajectorys_windows_in_one_block(self):
        """This test aims to verify that shuffled windows retain source locality.

        Test ID: SW18
        Given: Three trajectories each contribute 81 windows.
        When: Inspect the seeded training permutation.
        Expect: The source index changes only twice, with every source covered once.
        Why: Grouping starts allows source reads to be reused between model batches.
        """
        sampler = eager_loaders(eager_case(counts=(3, 1, 1))).train.sampler
        source_order = [index // 81 for index in sampler]
        transitions = [source_order[0]]
        for source in source_order[1:]:
            if source != transitions[-1]:
                transitions.append(source)
        self.assertCountEqual(transitions, [0, 1, 2])

    def test_distributed_ranks_partition_windows_with_equal_step_counts(self):
        """This test aims to verify that distributed window training has exact equal coverage.

        Test ID: SW19
        Given: Three four-frame training sources each supply two windows and two ranks.
        When: Iterate both ranks with batch size two.
        Expect: Rank ID sets are disjoint, cover all six windows and each has two steps.
        Why: Training may divide by window count even when trajectory count does not divide.
        """
        case = eager_case(frames=4, history=1, counts=(3, 2, 2))
        ranks = [
            eager_loaders(case, rollout_steps=2, batch_size=2, world_size=2, rank=rank)
            for rank in range(2)
        ]
        assigned = [list(result.train.sampler) for result in ranks]
        self.assertTrue(set(assigned[0]).isdisjoint(assigned[1]))
        self.assertCountEqual(assigned[0] + assigned[1], range(6))
        self.assertEqual([len(result.train) for result in ranks], [2, 2])
        self.assertEqual(
            [[len(batch[0]) for batch in result.train] for result in ranks],
            [[2, 1], [2, 1]],
        )

    def test_distributed_training_rejects_nondivisible_window_count(self):
        """This test aims to verify that distributed windows are never padded or dropped.

        Test ID: SW20
        Given: One source contributes 81 training windows and evaluation roles divide by two.
        When: Build loaders for two ranks.
        Expect: ValueError identifies 81 train windows and world_size two.
        Why: Equal rank steps must not duplicate or silently omit scientific observations.
        """
        with self.assertRaisesRegex(ValueError, "train has 81 windows.*world_size 2"):
            eager_loaders(eager_case(counts=(1, 2, 2)), world_size=2)

    def test_evaluation_still_requires_divisible_trajectory_counts(self):
        """This test aims to verify that windowing does not weaken held-out coverage checks.

        Test ID: SW21
        Given: Six training windows divide by two ranks but validation has three trajectories.
        When: Build loaders for two ranks.
        Expect: ValueError identifies the validation trajectory count.
        Why: Evaluation must retain exact complete trajectory membership without padding.
        """
        case = eager_case(frames=4, history=1, counts=(3, 3, 2))
        with self.assertRaisesRegex(ValueError, "val has 3 trajectories.*world_size 2"):
            eager_loaders(case, rollout_steps=2, world_size=2)

    def test_lazy_distributed_shards_cover_windows_before_any_reads(self):
        """This test aims to verify that lazy rank setup partitions starts using metadata.

        Test ID: SW22
        Given: Three four-frame training sources contribute six windows over two ranks.
        When: Construct each rank and inspect its training sampler.
        Expect: The ranks cover all six window IDs once without reading any source.
        Why: Distributed preparation must remain inexpensive for external collections.
        """
        assigned = []
        for rank in range(2):
            result, reader = lazy_loaders(
                frames=4,
                history=1,
                counts=(3, 2, 2),
                rollout_steps=2,
                world_size=2,
                rank=rank,
            )
            assigned.extend(result.train.sampler)
            self.assertEqual(reader.calls, [])
        self.assertCountEqual(assigned, range(6))
