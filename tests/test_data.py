"""Check configured Datum cases, saved roles and trajectory layout."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "datum" / "src"))

from datum.config import GeneratedSourceConfig
from datum.preparation import load_prepared, prepare_generated
from datum.records import Field
from datum.sources.generated import generate
from operatorbench.data import load_case
from operatorbench.data_config import parse_case_config
from operatorbench.case_data import load_source_case


def request():
    """Describe a small generated case and its three disjoint roles."""
    return {
        "workers": 1,
        "fold": 0,
        "split": {"policy": "group_kfold", "n_splits": 3, "seed": 43},
        "cases": [
            {
                "name": "diffusion",
                "path": "data/diffusion",
                "field": "state",
                "source": {
                    "source_id": "diffusion-test",
                    "provider": "datum",
                    "problem": "controlled_diffusion",
                    "n_records": 6,
                    "generation_seed": 31,
                    "parameters": {"N": 8, "T": 3, "dt": 0.1, "ic_max_mode": 2},
                },
            }
        ],
    }


class DataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="operatorbench-data-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config_path = self.root / "cases.json"
        self.config = request()
        self.rollout = {"history": 1, "frames": 3}
        self.write_config()

    def write_config(self):
        experiment = {"data": self.config, "rollout": self.rollout}
        self.config_path.write_text(json.dumps(experiment), encoding="utf-8")

    def test_missing_case_is_saved(self):
        """This test aims to verify that load_case saves a missing generated preparation.

        Test ID: DT01
        Given: A diffusion case pointing to a missing relative directory.
        When: Load the case.
        Expect: Datum's preparation manifest, split and fold CSVs exist at that path.
        Why: Later experiments must replay the saved data and assignments.
        """
        case = load_case(self.config_path, "diffusion")
        self.assertEqual(case.path, self.root / "data" / "diffusion")
        for name in ("preparation.json", "split.csv", "folds.csv"):
            self.assertTrue((case.path / name).is_file())

    def test_configured_workers_reach_datum(self):
        """This test aims to verify that load_case passes the generation worker count to Datum.

        Test ID: DT02
        Given: A missing six-trajectory case configured with two generation workers.
        When: Load it while observing calls to Datum preparation.
        Expect: Preparation receives workers=2 and saves the case.
        Why: Users need direct control of generation parallelism.
        """
        self.config["workers"] = 2
        self.write_config()
        with patch(
            "operatorbench.data.prepare_generated", wraps=prepare_generated
        ) as prepare:
            load_case(self.config_path, "diffusion")
        self.assertEqual(prepare.call_args.kwargs["workers"], 2)

    def test_existing_case_is_reused(self):
        """This test aims to verify that load_case reuses a matching saved preparation.

        Test ID: DT03
        Given: A completed case and a configuration changing only worker count.
        When: Load it again with generation replaced by a deliberately failing dependency.
        Expect: Loading succeeds without invoking generation.
        Why: Execution worker counts must not cause scientific data to be regenerated.
        """
        load_case(self.config_path, "diffusion")
        self.config["workers"] = 2
        self.write_config()
        with patch(
            "operatorbench.data.prepare_generated",
            side_effect=AssertionError("unexpected generation"),
        ):
            load_case(self.config_path, "diffusion")

    def test_saved_roles_are_disjoint(self):
        """This test aims to verify that load_case returns disjoint saved scientific groups.

        Test ID: DT04
        Given: Six independent trajectories split into three group folds.
        When: Load fold zero.
        Expect: Train, validation and test group sets are pairwise disjoint and each contains two groups.
        Why: No trajectory group may leak between training and evaluation roles.
        """
        case = load_case(self.config_path, "diffusion")
        groups = [set(role.group_ids) for role in (case.train, case.val, case.test)]
        self.assertEqual([len(group) for group in groups], [2, 2, 2])
        self.assertFalse(
            groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]
        )

    def test_returned_ids_match_saved_fold(self):
        """This test aims to verify that load_case returns the authoritative saved memberships.

        Test ID: DT05
        Given: A prepared three-fold case and requested fold one.
        When: Compare each returned role to Datum's loaded split CSV.
        Expect: Each role's record and group IDs match the saved order exactly.
        Why: Loading must not reshuffle or recreate saved assignments.
        """
        self.config["fold"] = 1
        self.write_config()
        case = load_case(self.config_path, "diffusion")
        _, plan = load_prepared(case.path)
        for name in ("train", "val", "test"):
            with self.subTest(role=name):
                actual = getattr(case, name)
                expected = getattr(plan.folds[1], name)
                self.assertEqual(
                    list(zip(actual.record_ids, actual.group_ids)),
                    [(ref.record_id, ref.group_id) for ref in expected],
                )

    def test_trajectories_match_datum_values_and_channel_layout(self):
        """This test aims to verify that load_case converts each trajectory into time-x-y-channel order.

        Test ID: DT06
        Given: Independently generated Datum diffusion records keyed by record ID.
        When: Compare each role's trajectory to its original record.
        Expect: Every returned float32 tensor equals its matching field after moving channel last.
        Why: Temporal or channel transposition errors would train on incorrect physical values.
        """
        case = load_case(self.config_path, "diffusion")
        records = generate(GeneratedSourceConfig(**self.config["cases"][0]["source"]))
        by_id = {record.record_id: record for record in records}
        for role in (case.train, case.val, case.test):
            self.assertEqual(role.trajectories.shape, (2, 3, 8, 8, 1))
            self.assertEqual(role.trajectories.dtype, torch.float32)
            for i, record_id in enumerate(role.record_ids):
                expected = by_id[record_id].fields["state"].values.transpose(0, 2, 3, 1)
                np.testing.assert_array_equal(
                    role.trajectories[i].numpy(), expected.astype(np.float32)
                )

    def test_times_match_datum(self):
        """This test aims to verify that load_case returns the physical observation times.

        Test ID: DT07
        Given: Three diffusion frames saved at 0.1 time-unit intervals.
        When: Load the case.
        Expect: The returned times are [0, 0.1, 0.2] as float64.
        Why: A frame index alone is not a physical time.
        """
        case = load_case(self.config_path, "diffusion")
        np.testing.assert_array_equal(
            case.times, np.array([0.0, 0.1, 0.2], dtype=np.float64)
        )

    def test_reuse_rejects_changed_source(self):
        """This test aims to verify that load_case rejects a saved case requested with a different source.

        Test ID: DT08
        Given: A saved case generated with seed 31 and a new request with seed 32.
        When: Load the same destination.
        Expect: ValueError identifies the differing source configuration.
        Why: A reused path must not silently serve trajectories from another experiment.
        """
        load_case(self.config_path, "diffusion")
        self.config["cases"][0]["source"]["generation_seed"] = 32
        self.write_config()
        with self.assertRaisesRegex(ValueError, "source does not match"):
            load_case(self.config_path, "diffusion")

    def test_reuse_rejects_changed_split(self):
        """This test aims to verify that load_case rejects a saved case requested with a different split.

        Test ID: DT09
        Given: A saved case split with seed 43 and a new request with seed 44.
        When: Load the same destination.
        Expect: ValueError identifies the differing split configuration.
        Why: A request must not silently select an older fold assignment.
        """
        load_case(self.config_path, "diffusion")
        self.config["split"]["seed"] = 44
        self.write_config()
        with self.assertRaisesRegex(ValueError, "split does not match"):
            load_case(self.config_path, "diffusion")

    def test_invalid_fold_fails_before_generation(self):
        """This test aims to verify that load_case rejects a fold outside the configured range.

        Test ID: DT10
        Given: Three configured folds and requested fold three.
        When: Load the missing case with generation replaced by a deliberately failing dependency.
        Expect: ValueError identifies the fold count and generation is not invoked.
        Why: Invalid fold settings should not trigger expensive simulations.
        """
        self.config["fold"] = 3
        self.write_config()
        with patch(
            "operatorbench.data.prepare_generated",
            side_effect=AssertionError("unexpected generation"),
        ):
            with self.assertRaisesRegex(ValueError, "fold exceeds"):
                load_case(self.config_path, "diffusion")

    def test_invalid_generation_worker_count_is_rejected(self):
        """This test aims to verify that load_case requires positive integer generation workers.

        Test ID: DT11
        Given: Generation worker counts zero, negative, True or 1.5.
        When: Load the case.
        Expect: Each invalid worker count raises an error identifying workers.
        Why: Generation process counts must not be inferred or silently coerced.
        """
        for workers in (0, -1, True, 1.5):
            self.config["workers"] = workers
            self.write_config()
            with (
                self.subTest(workers=workers),
                self.assertRaisesRegex((TypeError, ValueError), "workers"),
            ):
                load_case(self.config_path, "diffusion")

    def test_selects_named_case(self):
        """This test aims to verify that load_case selects only the requested case.

        Test ID: DT12
        Given: Two cases with different names, paths and generation seeds.
        When: Load the second case.
        Expect: The second preparation is created and the first path remains absent.
        Why: Selecting one problem must not generate unrelated problems.
        """
        second = copy.deepcopy(self.config["cases"][0])
        second.update(name="second", path="data/second")
        second["source"]["generation_seed"] = 32
        self.config["cases"].append(second)
        self.write_config()
        case = load_case(self.config_path, "second")
        self.assertTrue(case.path.exists())
        self.assertFalse((self.root / "data" / "diffusion").exists())

    def test_duplicate_cases_are_rejected(self):
        """This test aims to verify that load_case rejects duplicate case names.

        Test ID: DT13
        Given: Two case entries both named diffusion.
        When: Load diffusion.
        Expect: ValueError requires unique case names.
        Why: Case selection must have only one meaning.
        """
        self.config["cases"].append(copy.deepcopy(self.config["cases"][0]))
        self.write_config()
        with self.assertRaisesRegex(ValueError, "case names must be unique"):
            load_case(self.config_path, "diffusion")

    def test_duplicate_json_keys_are_rejected(self):
        """This test aims to verify that load_case rejects duplicate keys in JSON.

        Test ID: DT14
        Given: A JSON object declaring workers twice with different values.
        When: Load a case.
        Expect: ValueError names the duplicate workers key.
        Why: Silently choosing a value would make the experiment configuration ambiguous.
        """
        self.config_path.write_text('{"workers":1,"workers":2}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON key.*workers"):
            load_case(self.config_path, "diffusion")

    def test_missing_field_is_rejected(self):
        """This test aims to verify that load_case rejects a field absent from the saved records.

        Test ID: DT15
        Given: A generated diffusion case requesting the nonexistent field pressure.
        When: Load the case.
        Expect: ValueError identifies the missing field and record.
        Why: The adapter must not silently select a different physical variable.
        """
        self.config["cases"][0]["field"] = "pressure"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "has no field 'pressure'"):
            load_case(self.config_path, "diffusion")

    def test_repeated_holdout_uses_saved_roles(self):
        """This test aims to verify that load_case supports saved repeated holdout folds.

        Test ID: DT16
        Given: Six trajectories with one validation group, one test group and two repeats.
        When: Load repeat one.
        Expect: The saved roles contain four train, one validation and one test trajectory.
        Why: Both Datum split policies must preserve their whole-group assignments.
        """
        self.config["fold"] = 1
        self.config["split"] = {
            "policy": "repeated_holdout",
            "n_repeats": 2,
            "n_val_groups": 1,
            "n_test_groups": 1,
            "test_policy": "fixed",
            "seed": 43,
        }
        self.write_config()
        case = load_case(self.config_path, "diffusion")
        self.assertEqual(
            [len(role.record_ids) for role in (case.train, case.val, case.test)],
            [4, 1, 1],
        )

    def test_source_identity_is_preserved(self):
        """This test aims to verify that load_case retains each trajectory's source ID.

        Test ID: DT17
        Given: Six generated records with source_id diffusion-test.
        When: Load the saved roles.
        Expect: Every returned trajectory has source ID diffusion-test.
        Why: Source provenance must remain associated with its trajectory.
        """
        case = load_case(self.config_path, "diffusion")
        for role in (case.train, case.val, case.test):
            self.assertEqual(
                role.source_ids, ("diffusion-test",) * len(role.record_ids)
            )

    def test_related_records_remain_in_one_role(self):
        """This test aims to verify that load_case keeps records with shared groups together.

        Test ID: DT18
        Given: Six generated records arranged as three groups of two related records.
        When: Save and load a three-fold case.
        Expect: Each group's two records appear in the same role.
        Why: Related trajectory fragments must not leak between training and evaluation.
        """
        source = GeneratedSourceConfig(**self.config["cases"][0]["source"])
        records = generate(source)
        related = tuple(
            replace(record, group_id=f"group-{i // 2}")
            for i, record in enumerate(records)
        )
        with patch("datum.preparation.generate", return_value=related):
            case = load_case(self.config_path, "diffusion")
        for role in (case.train, case.val, case.test):
            self.assertEqual(len(role.group_ids), 2)
            self.assertEqual(len(set(role.group_ids)), 1)

    def test_multiple_channels_keep_their_order(self):
        """This test aims to verify that load_case retains multiple physical channels in order.

        Test ID: DT19
        Given: Wave records with displacement followed by velocity.
        When: Compare the returned train tensors with independently generated fields.
        Expect: Each time-x-y-channel tensor matches the two original channels in order.
        Why: Swapping displacement and velocity would change the training problem.
        """
        self.config["cases"][0]["source"]["problem"] = "controlled_wave"
        self.write_config()
        case = load_case(self.config_path, "diffusion")
        source = GeneratedSourceConfig(**self.config["cases"][0]["source"])
        records = {record.record_id: record for record in generate(source)}
        self.assertEqual(case.train.trajectories.shape, (2, 3, 8, 8, 2))
        for index, record_id in enumerate(case.train.record_ids):
            expected = records[record_id].fields["state"].values.transpose(0, 2, 3, 1)
            np.testing.assert_array_equal(
                case.train.trajectories[index].numpy(), expected.astype(np.float32)
            )

    def test_same_seed_creates_same_saved_roles(self):
        """This test aims to verify that load_case creates the same split from the same seed.

        Test ID: DT20
        Given: Two new destinations with identical source and split configurations.
        When: Generate and load both cases.
        Expect: Each role contains the same record IDs in the same order.
        Why: Repeating a seeded setup must not change its initial fold assignment.
        """
        first = load_case(self.config_path, "diffusion")
        self.config["cases"][0]["path"] = "data/second"
        self.write_config()
        second = load_case(self.config_path, "diffusion")
        for name in ("train", "val", "test"):
            self.assertEqual(
                getattr(first, name).record_ids, getattr(second, name).record_ids
            )

    def test_rollout_keeps_selected_initial_frames(self):
        """This test aims to verify that load_case selects the first configured frames.

        Test ID: DT22
        Given: Five generated diffusion frames and a four-frame rollout interval.
        When: Compare the saved train trajectories with their original records.
        Expect: Each train trajectory contains exactly its first four frames in order.
        Why: Full-protocol training starts at the beginning of each trajectory.
        """
        self.config["cases"][0]["source"]["parameters"]["T"] = 5
        self.rollout = {"history": 2, "frames": 4}
        self.write_config()
        case = load_case(self.config_path, "diffusion")
        source = GeneratedSourceConfig(**self.config["cases"][0]["source"])
        records = {record.record_id: record for record in generate(source)}
        for i, record_id in enumerate(case.train.record_ids):
            expected = (
                records[record_id].fields["state"].values[:4].transpose(0, 2, 3, 1)
            )
            np.testing.assert_array_equal(
                case.train.trajectories[i].numpy(), expected.astype(np.float32)
            )

    def test_rollout_context_and_targets_use_consecutive_frames(self):
        """This test aims to verify that load_case exposes the configured forecast boundary.

        Test ID: DT23
        Given: Four selected frames and a two-frame history.
        When: Slice train trajectories using the returned history length.
        Expect: Context holds frames zero and one, and targets hold frames two and three.
        Why: Full rollout must forecast immediately after its context without skipping frames.
        """
        self.config["cases"][0]["source"]["parameters"]["T"] = 5
        self.rollout = {"history": 2, "frames": 4}
        self.write_config()
        case = load_case(self.config_path, "diffusion")
        source = GeneratedSourceConfig(**self.config["cases"][0]["source"])
        records = {record.record_id: record for record in generate(source)}
        for i, record_id in enumerate(case.train.record_ids):
            expected = records[record_id].fields["state"].values.transpose(0, 2, 3, 1)
            expected = expected.astype(np.float32)
            np.testing.assert_array_equal(
                case.train.trajectories[i, : case.history].numpy(), expected[:2]
            )
            np.testing.assert_array_equal(
                case.train.trajectories[i, case.history :].numpy(), expected[2:4]
            )

    def test_rollout_truncates_times(self):
        """This test aims to verify that load_case returns times for the selected frames.

        Test ID: DT24
        Given: Five frames at 0.1 time-unit intervals and a three-frame interval.
        When: Load the case.
        Expect: Its times are 0, 0.1 and 0.2.
        Why: Frame coordinates must describe exactly the returned trajectory values.
        """
        self.config["cases"][0]["source"]["parameters"]["T"] = 5
        self.write_config()
        case = load_case(self.config_path, "diffusion")
        np.testing.assert_array_equal(case.times, np.array([0.0, 0.1, 0.2]))

    def test_full_fifty_frame_rollout_uses_ten_frame_context(self):
        """This test aims to verify that load_case prepares a fifty-frame full rollout.

        Test ID: DT29
        Given: Six trajectories with 50 frames and a history of 10 frames.
        When: Split each role at its returned history length.
        Expect: Every trajectory has 10 context frames and 40 forecast targets.
        Why: The full 50-frame protocol forecasts the entire remaining trajectory.
        """
        self.config["cases"][0]["source"]["parameters"]["T"] = 50
        self.rollout = {"history": 10, "frames": 50}
        self.write_config()
        case = load_case(self.config_path, "diffusion")
        for role in (case.train, case.val, case.test):
            self.assertEqual(
                role.trajectories[:, : case.history].shape, (2, 10, 8, 8, 1)
            )
            self.assertEqual(
                role.trajectories[:, case.history :].shape, (2, 40, 8, 8, 1)
            )

    def test_example_configuration_prepares_data(self):
        """This test aims to verify that the example configuration prepares a rollout.

        Test ID: DT30
        Given: The example experiment with six small trajectories in a temporary directory.
        When: Load its diffusion case.
        Expect: Each role contains 50 frames and the history length is 10.
        Why: The configuration should work without a large simulation or repository data.
        """
        example = Path(__file__).resolve().parent / "fixtures" / "single_experiment.json"
        raw = json.loads(example.read_text())["data"]["cases"][0]
        raw["split"]["n_splits"] = 3
        raw["source"]["n_records"] = 6
        raw["source"]["parameters"]["N"] = 8
        raw["artifact_path"] = str(self.root / "example-data")
        spec = parse_case_config(raw, base_dir=self.root)
        case = load_source_case(spec, 0).eager
        self.assertEqual(case.history, 10)
        for role in (case.train, case.val, case.test):
            self.assertEqual(role.trajectories.shape[1], 50)

    def test_rollout_rejects_more_frames_than_generated(self):
        """This test aims to verify that load_case rejects a forecast interval longer than its data.

        Test ID: DT25
        Given: Three generated frames and a request for four selected frames.
        When: Load the case.
        Expect: A ValueError identifies the requested and available frame counts.
        Why: Silently shortening a forecast changes the experiment.
        """
        self.rollout["frames"] = 4
        self.write_config()
        with self.assertRaisesRegex(ValueError, "requests 4 frames.*only 3"):
            load_case(self.config_path, "diffusion")

    def test_rollout_rejects_history_without_targets_before_generation(self):
        """This test aims to verify that load_case rejects a history occupying the full interval.

        Test ID: DT26
        Given: A three-frame interval with three context frames.
        When: Load a case while generation is replaced by a deliberately failing dependency.
        Expect: A ValueError identifies rollout.history before generation is called.
        Why: A forecast needs at least one target and invalid settings should not run simulations.
        """
        self.rollout["history"] = 3
        self.write_config()
        with patch(
            "operatorbench.data.prepare_generated",
            side_effect=AssertionError("unexpected generation"),
        ):
            with self.assertRaisesRegex(ValueError, "rollout.history must be less"):
                load_case(self.config_path, "diffusion")

    def test_rollout_rejects_invalid_history(self):
        """This test aims to verify that load_case requires a positive integer history.

        Test ID: DT27
        Given: History settings zero, negative, a boolean and a fractional value.
        When: Load the case with each setting.
        Expect: Each raises an error identifying rollout.history.
        Why: Context length cannot be fractional, negative or empty.
        """
        for history in (0, -1, True, 1.5):
            self.rollout["history"] = history
            self.write_config()
            with (
                self.subTest(history=history),
                self.assertRaisesRegex((TypeError, ValueError), "rollout.history"),
            ):
                load_case(self.config_path, "diffusion")

    def test_rollout_rejects_invalid_frame_count(self):
        """This test aims to verify that load_case requires at least two integer frames.

        Test ID: DT28
        Given: Frame counts zero, one, a boolean and a fractional value.
        When: Load the case with each setting.
        Expect: Each raises an error identifying rollout.frames.
        Why: A forecast needs at least one context frame and one target frame.
        """
        for frames in (0, 1, True, 1.5):
            self.rollout["frames"] = frames
            self.write_config()
            with (
                self.subTest(frames=frames),
                self.assertRaisesRegex((TypeError, ValueError), "rollout.frames"),
            ):
                load_case(self.config_path, "diffusion")

    def test_different_frame_times_are_rejected(self):
        """This test aims to verify that load_case rejects trajectories with different times.

        Test ID: DT21
        Given: One generated record whose frame times differ from the other records.
        When: Save and load those records as a case.
        Expect: ValueError identifies the mismatched time coordinates.
        Why: A common time index must represent the same physical time in a batch.
        """
        source = GeneratedSourceConfig(**self.config["cases"][0]["source"])
        records = list(generate(source))
        original = records[0].fields["state"]
        coordinates = dict(original.coordinates)
        coordinates["time"] = coordinates["time"] * 2
        changed = Field(
            original.values,
            original.axes,
            unit=original.unit,
            channel_axis=original.channel_axis,
            channel_names=original.channel_names,
            evolution_axis=original.evolution_axis,
            coordinates=coordinates,
            coordinate_units=original.coordinate_units,
            metadata=original.metadata,
        )
        records[0] = replace(records[0], fields={"state": changed})
        with patch("datum.preparation.generate", return_value=tuple(records)):
            with self.assertRaisesRegex(ValueError, "matching time coordinates"):
                load_case(self.config_path, "diffusion")


if __name__ == "__main__":
    unittest.main()
