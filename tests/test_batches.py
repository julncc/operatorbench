"""Check trajectory batches, reproducible shuffling and role separation."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from datum.splits import RecordRef, make_split_plan
from operatorbench.data.batches import make_loaders
from operatorbench.data.containers import CaseData, RoleData
from operatorbench.data.data_config import parse_case_config
from operatorbench.data.case_data import load_source_case


def make_case(train=8, val=4, test=4):
    """Make small trajectories whose values identify both record and frame."""

    def role(start, count):
        ids = [str(index) for index in range(start, start + count)]
        times = torch.arange(50, dtype=torch.float32).reshape(1, 50, 1, 1, 1)
        records = torch.arange(start, start + count, dtype=torch.float32).reshape(
            -1, 1, 1, 1, 1
        )
        return RoleData(
            records * 100 + times, tuple(ids), tuple(ids), ("source",) * count
        )

    return CaseData(
        "example",
        Path("example"),
        0,
        role(0, train),
        role(train, val),
        role(train + val, test),
        np.arange(50, dtype=np.float64),
        10,
    )


def loaders(case, **settings):
    options = {"batch_size": 3, "workers": 0, "seed": 17}
    options.update(settings)
    return make_loaders(case, **options)


class BatchTests(unittest.TestCase):
    def test_saved_datum_case_produces_matching_validation_batches(self):
        """This test aims to verify that make_loaders batches a prepared Datum case.

        Test ID: BT28
        Given: Six generated trajectories saved in three disjoint roles.
        When: Load the case and read its validation batch.
        Expect: Context and targets match the saved validation trajectories in order.
        Why: The batch API must consume actual Datum data without changing its roles or frames.
        """
        example = (
            Path(__file__).resolve().parent / "fixtures" / "single_experiment.json"
        )
        settings = json.loads(example.read_text(encoding="utf-8"))
        config = settings["data"]["cases"][0]
        config["split"]["n_splits"] = 3
        config["source"]["n_records"] = 6
        config["source"]["parameters"]["N"] = 8
        with tempfile.TemporaryDirectory() as directory:
            config["artifact_path"] = "data"
            spec = parse_case_config(config, base_dir=directory)
            case = load_source_case(spec, 0).eager
            context, targets = next(iter(loaders(case).val))
        torch.testing.assert_close(context, case.val.trajectories[:, : case.history])
        torch.testing.assert_close(targets, case.val.trajectories[:, case.history :])

    def test_missing_identity_is_rejected(self):
        """This test aims to verify that make_loaders requires an identity for each trajectory.

        Test ID: BT22
        Given: Eight train trajectories and seven train record IDs.
        When: Build loaders.
        Expect: A ValueError identifies the train identity count.
        Why: Leakage checks need an identity for every sample.
        """
        case = make_case()
        train = replace(case.train, record_ids=case.train.record_ids[:-1])
        with self.assertRaisesRegex(ValueError, "train identities must match"):
            loaders(replace(case, train=train))

    def test_duplicate_record_in_one_role_is_rejected(self):
        """This test aims to verify that make_loaders rejects repeated record IDs within a role.

        Test ID: BT23
        Given: Two training trajectories with the same record ID.
        When: Build loaders.
        Expect: A ValueError requires unique train record IDs.
        Why: A record should not silently be counted twice in an epoch.
        """
        case = make_case()
        ids = (
            case.train.record_ids[0],
            case.train.record_ids[0],
            *case.train.record_ids[2:],
        )
        with self.assertRaisesRegex(ValueError, "train record IDs must be unique"):
            loaders(replace(case, train=replace(case.train, record_ids=ids)))

    def test_repeated_group_inside_one_role_is_allowed(self):
        """This test aims to verify that make_loaders accepts related records in one role.

        Test ID: BT24
        Given: Two training records belonging to the same scientific group.
        When: Build loaders.
        Expect: All eight training records remain available.
        Why: Fragments may share a group when they stay in the same role.
        """
        case = make_case()
        groups = (
            case.train.group_ids[0],
            case.train.group_ids[0],
            *case.train.group_ids[2:],
        )
        train = replace(case.train, group_ids=groups)
        self.assertEqual(len(loaders(replace(case, train=train)).train.dataset), 8)

    def test_inconsistent_trajectory_shapes_are_rejected(self):
        """This test aims to verify that make_loaders rejects different role trajectory shapes.

        Test ID: BT25
        Given: Fifty training frames and 49 validation frames.
        When: Build loaders.
        Expect: A ValueError requires matching role shapes.
        Why: All roles must use the same configured forecast interval and grid.
        """
        case = make_case()
        val = replace(case.val, trajectories=case.val.trajectories[:, :-1])
        with self.assertRaisesRegex(ValueError, "must have matching shapes"):
            loaders(replace(case, val=val))

    def test_history_must_leave_target_frame(self):
        """This test aims to verify that make_loaders requires a forecast target.

        Test ID: BT26
        Given: Fifty-frame trajectories and a history of 50.
        When: Build loaders.
        Expect: A ValueError identifies the missing target frame.
        Why: Autoregressive training needs at least one frame to predict.
        """
        with self.assertRaisesRegex(ValueError, "leave at least one target"):
            loaders(replace(make_case(), history=50))

    def test_invalid_seed_is_rejected(self):
        """This test aims to verify that make_loaders requires a nonnegative integer seed.

        Test ID: BT27
        Given: Negative, boolean and fractional seed values.
        When: Build loaders with each value.
        Expect: Each raises an error identifying seed.
        Why: The training permutation needs an explicit reproducible seed.
        """
        for value in (-1, True, 1.5):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "seed"),
            ):
                loaders(make_case(), seed=value)

    def test_context_and_targets_preserve_frames(self):
        """This test aims to verify that make_loaders splits each trajectory at its history length.

        Test ID: BT01
        Given: A 50-frame trajectory whose values identify each frame and a ten-frame history.
        When: Read the first validation sample.
        Expect: The context contains frames 0 to 9 and the target contains frames 10 to 49.
        Why: Forecast targets must immediately follow their own trajectory's context.
        """
        case = make_case()
        context, target = next(iter(loaders(case).val))
        torch.testing.assert_close(context[0], case.val.trajectories[0, :10])
        torch.testing.assert_close(target[0], case.val.trajectories[0, 10:])

    def test_full_rollout_batch_shapes(self):
        """This test aims to verify that make_loaders batches complete 50-frame rollouts.

        Test ID: BT02
        Given: A ten-frame history and a per-rank batch size of three.
        When: Read one training batch.
        Expect: Context has shape (3, 10, 1, 1, 1) and targets have shape (3, 40, 1, 1, 1).
        Why: One training sample must correspond to one complete forecast trajectory.
        """
        context, target = next(iter(loaders(make_case()).train))
        self.assertEqual(context.shape, (3, 10, 1, 1, 1))
        self.assertEqual(target.shape, (3, 40, 1, 1, 1))

    def test_training_visits_every_trajectory_once(self):
        """This test aims to verify that make_loaders visits every training trajectory once per epoch.

        Test ID: BT03
        Given: Eight distinct training trajectories.
        When: Iterate through one shuffled epoch.
        Expect: Each training index occurs exactly once.
        Why: Training must neither omit nor duplicate trajectories within an epoch.
        """
        order = list(loaders(make_case()).train.sampler)
        self.assertCountEqual(order, range(8))

    def test_last_partial_batch_is_kept(self):
        """This test aims to verify that make_loaders retains the final partial training batch.

        Test ID: BT04
        Given: Eight trajectories and batch size three.
        When: Iterate through the training loader.
        Expect: Batch sizes are three, three and two.
        Why: Trajectories must not disappear when a batch is incomplete.
        """
        sizes = [len(context) for context, _ in loaders(make_case()).train]
        self.assertEqual(sizes, [3, 3, 2])

    def test_same_seed_and_epoch_give_same_shuffle(self):
        """This test aims to verify that make_loaders reproduces a seeded epoch's training order.

        Test ID: BT05
        Given: Two loaders with seed 17 and epoch four.
        When: Inspect their training permutations.
        Expect: Both index orders are identical.
        Why: A fixed seed and epoch must reproduce sample ordering.
        """
        first, second = loaders(make_case()), loaders(make_case())
        first.set_epoch(4)
        second.set_epoch(4)
        self.assertEqual(list(first.train.sampler), list(second.train.sampler))

    def test_different_epochs_change_shuffle(self):
        """This test aims to verify that set_epoch changes the seeded training permutation.

        Test ID: BT06
        Given: Eight training trajectories with seed 17.
        When: Inspect the permutation at epochs zero and one.
        Expect: The two index orders differ.
        Why: Reusing a fixed permutation each epoch would remove epoch-wise shuffling.
        """
        result = loaders(make_case())
        result.set_epoch(0)
        first = list(result.train.sampler)
        result.set_epoch(1)
        self.assertNotEqual(first, list(result.train.sampler))

    def test_shuffle_does_not_consume_global_random_state(self):
        """This test aims to verify that make_loaders uses a local random generator.

        Test ID: BT07
        Given: A saved global PyTorch RNG state and a seeded training loader.
        When: Iterate through one training epoch.
        Expect: The global RNG state is unchanged.
        Why: Data order should not silently change model initialization or other randomness.
        """
        torch.manual_seed(101)
        before = torch.random.get_rng_state()
        list(loaders(make_case()).train)
        torch.testing.assert_close(torch.random.get_rng_state(), before)

    def test_validation_and_test_order_is_fixed(self):
        """This test aims to verify that make_loaders keeps validation and test order fixed.

        Test ID: BT08
        Given: A validation and test role with four trajectories each.
        When: Inspect their sampler orders in two training epochs.
        Expect: Both roles remain in saved index order for both epochs.
        Why: Evaluation order should be repeatable and independent of training shuffling.
        """
        result = loaders(make_case())
        for epoch in (0, 1):
            result.set_epoch(epoch)
            for loader in (result.val, result.test):
                with self.subTest(epoch=epoch, role=id(loader)):
                    self.assertEqual(list(loader.sampler), list(range(4)))

    def test_distributed_training_has_no_missing_or_repeated_trajectories(self):
        """This test aims to verify that make_loaders partitions training samples across eight ranks.

        Test ID: BT09
        Given: 1,024 training trajectories, eight ranks and the same seed and epoch.
        When: Combine the training sampler indices from every rank.
        Expect: Each index from zero to 1,023 occurs exactly once.
        Why: Distributed training must not pad, repeat or omit training trajectories.
        """
        case = make_case(1024, 128, 128)
        indices = []
        for rank in range(8):
            result = loaders(case, world_size=8, rank=rank)
            result.set_epoch(3)
            indices.extend(result.train.sampler)
        self.assertCountEqual(indices, range(1024))

    def test_distributed_validation_has_no_missing_or_repeated_trajectories(self):
        """This test aims to verify that make_loaders partitions validation across eight ranks.

        Test ID: BT10
        Given: 128 validation trajectories and eight ranks.
        When: Combine their validation sampler indices.
        Expect: Each index from zero to 127 occurs exactly once.
        Why: Duplicated validation samples would bias evaluation metrics.
        """
        case = make_case(1024, 128, 128)
        indices = []
        for rank in range(8):
            indices.extend(loaders(case, world_size=8, rank=rank).val.sampler)
        self.assertCountEqual(indices, range(128))

    def test_distributed_test_has_no_missing_or_repeated_trajectories(self):
        """This test aims to verify that make_loaders partitions test data across eight ranks.

        Test ID: BT11
        Given: 128 test trajectories and eight ranks.
        When: Combine their test sampler indices.
        Expect: Each index from zero to 127 occurs exactly once.
        Why: Each held-out trajectory must contribute once to test metrics.
        """
        case = make_case(1024, 128, 128)
        indices = []
        for rank in range(8):
            indices.extend(loaders(case, world_size=8, rank=rank).test.sampler)
        self.assertCountEqual(indices, range(128))

    def test_nondivisible_role_marks_repeats_as_padding(self):
        """This test aims to verify that make_loaders excludes held-out repeats with validity masks.

        Test ID: BT12
        Given: Eight train, four validation and five test trajectories on two ranks.
        When: Read both distributed test loaders and retain valid assignments.
        Expect: Six assignments include all five original trajectories and one invalid repeat.
        Why: Equal rank execution must not count a padded trajectory twice in metrics.
        """
        observed = []
        padding = 0
        for rank in range(2):
            result = loaders(make_case(test=5), world_size=2, rank=rank)
            self.assertEqual(len(result.test.dataset), 5)
            for batch in result.test:
                context, _ = batch["data"]
                valid = batch["valid"]
                observed.extend((context[valid, 0, 0, 0, 0] / 100).tolist())
                padding += int((~valid).sum())
        self.assertCountEqual(observed, range(12, 17))
        self.assertEqual(padding, 1)

    def test_nine_validation_trajectories_pad_to_eight_equal_rank_loaders(self):
        """This test aims to verify that nine validation trajectories run on eight ranks.

        Test ID: BT29
        Given: Eight training trajectories, nine validation trajectories and eight ranks.
        When: Read every rank's validation assignments with batch size one.
        Expect: Each rank has two batches, with nine valid samples and seven ignored repeats.
        Why: A small official validation split must remain usable on an eight-GPU node.
        """
        case = make_case(train=8, val=9, test=1)
        observed, padding = [], 0
        for rank in range(8):
            result = loaders(case, world_size=8, rank=rank, batch_size=1)
            self.assertEqual(len(result.val), 2)
            for batch in result.val:
                context, _ = batch["data"]
                valid = batch["valid"]
                observed.extend((context[valid, 0, 0, 0, 0] / 100).tolist())
                padding += int((~valid).sum())
        self.assertCountEqual(observed, range(8, 17))
        self.assertEqual(padding, 7)

    def test_shared_group_between_roles_is_rejected(self):
        """This test aims to verify that make_loaders rejects a scientific group shared across roles.

        Test ID: BT13
        Given: Validation with a group ID also present in training.
        When: Build loaders.
        Expect: A ValueError names the overlapping train and val groups.
        Why: Related trajectories must not leak across training and validation.
        """
        case = make_case()
        val = replace(
            case.val, group_ids=(case.train.group_ids[0], *case.val.group_ids[1:])
        )
        with self.assertRaisesRegex(
            ValueError, "group IDs overlap between train and val"
        ):
            loaders(replace(case, val=val))

    def test_shared_record_between_roles_is_rejected(self):
        """This test aims to verify that make_loaders rejects a record shared across roles.

        Test ID: BT14
        Given: Test data with a record ID also present in training.
        When: Build loaders.
        Expect: A ValueError names the overlapping train and test records.
        Why: A trajectory must not appear in both training and held-out evaluation.
        """
        case = make_case()
        test = replace(
            case.test, record_ids=(case.train.record_ids[0], *case.test.record_ids[1:])
        )
        with self.assertRaisesRegex(
            ValueError, "record IDs overlap between train and test"
        ):
            loaders(replace(case, test=test))

    def test_same_source_across_roles_is_allowed(self):
        """This test aims to verify that make_loaders permits a common source ID across roles.

        Test ID: BT15
        Given: Independent train, validation and test groups from the same source.
        When: Build loaders.
        Expect: All three loaders are created.
        Why: A source identifies a dataset and does not by itself identify a trajectory.
        """
        result = loaders(make_case())
        self.assertEqual(
            (
                len(result.train.dataset),
                len(result.val.dataset),
                len(result.test.dataset),
            ),
            (8, 4, 4),
        )

    def test_configured_workers_load_identical_batches(self):
        """This test aims to verify that workers do not change the ordered validation samples.

        Test ID: BT16
        Given: The same validation role loaded with zero and two workers.
        When: Iterate both loaders.
        Expect: Their context and target batches are identical.
        Why: Worker count should change execution, not scientific data.
        """
        case = make_case()
        first = list(loaders(case, workers=0).val)
        second = list(loaders(case, workers=2).val)
        for (context1, target1), (context2, target2) in zip(first, second):
            torch.testing.assert_close(context1, context2)
            torch.testing.assert_close(target1, target2)

    def test_example_split_produces_requested_counts(self):
        """This test aims to verify that the example split yields the requested trajectory counts.

        Test ID: BT17
        Given: 1,280 independent groups and the single-experiment fixture's group-fold configuration.
        When: Build the seeded split without generating numerical trajectories.
        Expect: Each fold has 1,024 train, 128 validation and 128 test records.
        Why: The configuration must express the requested split before expensive generation.
        """
        path = Path(__file__).resolve().parent / "fixtures" / "single_experiment.json"
        config = json.loads(path.read_text(encoding="utf-8"))["data"]
        count = config["cases"][0]["source"]["n_records"]
        records = [RecordRef(str(i), str(i)) for i in range(count)]
        split = config["cases"][0]["split"]
        plan = make_split_plan(records, n_splits=split["n_splits"], seed=split["seed"])
        for fold in plan.folds:
            self.assertEqual(
                (len(fold.train), len(fold.val), len(fold.test)), (1024, 128, 128)
            )

    def test_invalid_batch_size_is_rejected(self):
        """This test aims to verify that make_loaders requires a positive integer batch size.

        Test ID: BT18
        Given: Zero, negative, boolean and fractional batch sizes.
        When: Build loaders with each setting.
        Expect: Each raises an error identifying batch_size.
        Why: Batch sizes must not be empty or silently coerced.
        """
        for value in (0, -1, True, 1.5):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "batch_size"),
            ):
                loaders(make_case(), batch_size=value)

    def test_invalid_worker_count_is_rejected(self):
        """This test aims to verify that make_loaders requires a nonnegative integer worker count.

        Test ID: BT19
        Given: Negative, boolean and fractional worker counts.
        When: Build loaders with each setting.
        Expect: Each raises an error identifying workers.
        Why: The number of loading processes must be explicit and valid.
        """
        for value in (-1, True, 1.5):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "workers"),
            ):
                loaders(make_case(), workers=value)

    def test_rank_must_be_inside_world(self):
        """This test aims to verify that make_loaders rejects a rank outside its world.

        Test ID: BT20
        Given: Two ranks and rank index two.
        When: Build loaders.
        Expect: A ValueError requires rank to be below world_size.
        Why: Every worker must receive a valid nonoverlapping sample shard.
        """
        with self.assertRaisesRegex(ValueError, "rank must be less"):
            loaders(make_case(), world_size=2, rank=2)

    def test_invalid_epoch_is_rejected(self):
        """This test aims to verify that set_epoch requires a nonnegative integer.

        Test ID: BT21
        Given: Negative, boolean and fractional epoch values.
        When: Set each epoch on a training loader.
        Expect: Each raises an error identifying epoch.
        Why: The shuffle seed must correspond to an explicit epoch number.
        """
        result = loaders(make_case())
        for value in (-1, True, 1.5):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "epoch"),
            ):
                result.set_epoch(value)
