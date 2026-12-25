"""Check source-neutral cases, official membership and replay before array I/O."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from datum.config import GeneratedSourceConfig, WellSourceConfig
from datum.preparation import GroupKFoldConfig, RepeatedHoldoutConfig, load_prepared
from datum.records import Field, Record
from datum.sources.well import WellCollection, index_well
from operatorbench.data.case_data import (
    check_case_paths,
    load_source_case,
    validate_snapshot,
)
from operatorbench.data.data_config import (
    CaseConfig,
    ForecastConfig,
    OfficialSplitConfig,
)
from operatorbench.data.trajectories import TrajectoryDataset


def generated_spec(root):
    return CaseConfig(
        name="diffusion",
        artifact_path=root / "generated",
        source=GeneratedSourceConfig(
            source_id="diffusion-fixture",
            provider="datum",
            problem="controlled_diffusion",
            n_records=6,
            generation_seed=31,
            parameters={"N": 8, "T": 3, "dt": 0.1, "ic_max_mode": 2},
        ),
        split=GroupKFoldConfig(n_splits=3, seed=43),
        task=ForecastConfig(fields=["state"], history=1, frames=3),
        folds=[0, 1, 2],
    )


def well_spec(root):
    return CaseConfig(
        name="well",
        artifact_path=root / "outputs",
        source=WellSourceConfig(
            source_id="well-fixture",
            dataset_id="fixture-v1",
            dataset_name="helmholtz_staircase",
            data_path=root / "raw",
            revision="local-fixture",
        ),
        split=OfficialSplitConfig(),
        task=ForecastConfig(fields=["state"], history=1, frames=3),
        folds=[0],
    )


def write_well(path, offset):
    """Encode sample/frame/spatial positions independently in tiny HDF5 data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.arange(36, dtype=np.float32).reshape(2, 3, 2, 3) + offset
    with h5py.File(path, "w") as handle:
        handle.attrs.update(
            dataset_name="helmholtz_staircase",
            n_spatial_dims=2,
            n_trajectories=2,
            grid_type="cartesian",
        )
        dimensions = handle.create_group("dimensions")
        dimensions.attrs["spatial_dims"] = ["x", "y"]
        for name, coordinates in (
            ("time", [0, 0.25, 0.75]),
            ("x", [-1, 2]),
            ("y", [0, 2, 5]),
        ):
            dataset = dimensions.create_dataset(name, data=coordinates)
            dataset.attrs["sample_varying"] = False
        for name in ("t0_fields", "t1_fields", "t2_fields", "scalars"):
            group = handle.create_group(name)
            group.attrs["field_names"] = np.asarray(
                ["state"] if name == "t0_fields" else [], dtype=h5py.string_dtype()
            )
            if name == "t0_fields":
                field = group.create_dataset("state", data=values)
                field.attrs.update(
                    sample_varying=True, time_varying=True, dim_varying=[True, True]
                )
        handle.create_group("boundary_conditions")


class CaseDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            prefix="operatorbench-source-case-"
        )
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def well(self):
        spec = well_spec(self.root)
        for native, offset in (("train", 0), ("valid", 100), ("test", 200)):
            write_well(spec.source.data_path / "data" / native / "tiny.h5", offset)
        return spec

    def test_generated_prepares_and_preserves_saved_membership(self):
        """This test aims to verify that load_source_case preserves generated saved roles.

        Test ID: SCD01
        Given: Six diffusion records and three requested generated folds.
        When: Load the missing preparation's second fold.
        Expect: Role references exactly equal Datum's saved fold and tensors stay eager.
        Why: Existing generated experiments need reproducible complete trajectories.
        """
        spec = generated_spec(self.root)
        case = load_source_case(spec, 1)
        records, plan = load_prepared(spec.artifact_path)
        self.assertEqual(case.membership, plan.folds[1])
        self.assertIs(case.train, case.eager.train)
        self.assertEqual(case.layout.shape, (3, 8, 8, 1))
        self.assertEqual(case.history, 1)
        self.assertEqual(case.name, "diffusion")
        self.assertEqual(case.path, spec.artifact_path)
        by_id = {record.record_id: record for record in records}
        reference = case.membership.train[0]
        expected = (
            by_id[reference.record_id].fields["state"].values.transpose(0, 2, 3, 1)
        )
        values, static = case.trajectory("train", 0)
        np.testing.assert_array_equal(values.numpy(), expected)
        self.assertIsNone(static)

    def test_generated_replay_never_regenerates(self):
        """This test aims to verify that load_source_case reuses generated preparation on replay.

        Test ID: SCD02
        Given: A complete generated case and its JSON-round-tripped snapshot.
        When: Replay with generation replaced by a deliberately failing dependency.
        Expect: The same snapshot and tensors return without generation.
        Why: Resuming must reuse authoritative saved data and membership.
        """
        spec = generated_spec(self.root)
        initial = load_source_case(spec, 0)
        snapshot = json.loads(json.dumps(initial.snapshot))
        with patch(
            "operatorbench.data.case_data.prepare_generated",
            side_effect=AssertionError("regeneration"),
        ):
            case = load_source_case(spec, 0, expected=snapshot, workers=2)
        self.assertEqual(case.snapshot, snapshot)
        torch.testing.assert_close(case.train.trajectories, initial.train.trajectories)

    def test_missing_preparation_is_not_recreated_on_resume(self):
        """This test aims to verify that load_source_case refuses missing resumed preparations.

        Test ID: SCD03
        Given: A generated snapshot and a different empty output directory.
        When: Replay using that snapshot while generation would fail if called.
        Expect: FileNotFoundError occurs and the new output directory remains absent.
        Why: Missing saved numerical data must not be silently regenerated.
        """
        spec = generated_spec(self.root)
        snapshot = load_source_case(spec, 0).snapshot
        moved = replace(spec, artifact_path=self.root / "missing")
        with patch(
            "operatorbench.data.case_data.prepare_generated",
            side_effect=AssertionError("regeneration"),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "missing saved"):
                load_source_case(moved, 0, expected=snapshot)
        self.assertFalse(moved.artifact_path.exists())

    def test_require_prepared_prevents_fresh_generation(self):
        """This test aims to verify that require_prepared prevents initial generation.

        Test ID: SCD04
        Given: A missing generated preparation with no expected snapshot.
        When: Load with require_prepared=True.
        Expect: FileNotFoundError occurs without creating its output directory.
        Why: Worker stages must only consume coordinator-prepared data.
        """
        spec = generated_spec(self.root)
        with self.assertRaises(FileNotFoundError):
            load_source_case(spec, 0, require_prepared=True)
        self.assertFalse(spec.artifact_path.exists())

    def test_existing_generated_source_mismatch_precedes_array_loading(self):
        """This test aims to verify that source mismatch fails before generated array loading.

        Test ID: SCD05
        Given: A saved diffusion preparation and a changed generation seed.
        When: Load while numerical loading is deliberately forbidden.
        Expect: A source mismatch is reported without calling load_prepared.
        Why: Contradictory scientific declarations must fail before costly array I/O.
        """
        spec = generated_spec(self.root)
        load_source_case(spec, 0)
        changed = replace(spec, source=replace(spec.source, generation_seed=99))
        with patch(
            "operatorbench.data.case_data.load_prepared",
            side_effect=AssertionError("array read"),
        ):
            with self.assertRaisesRegex(ValueError, "preparation source"):
                load_source_case(changed, 0)

    def test_existing_generated_split_mismatch_precedes_array_loading(self):
        """This test aims to verify that split mismatch fails before generated array loading.

        Test ID: SCD06
        Given: A saved generated preparation and a different requested split seed.
        When: Load while numerical loading is deliberately forbidden.
        Expect: A split mismatch is reported before load_prepared.
        Why: Loading must not silently change fold construction settings.
        """
        spec = generated_spec(self.root)
        load_source_case(spec, 0)
        changed = replace(spec, split=replace(spec.split, seed=99))
        with patch(
            "operatorbench.data.case_data.load_prepared",
            side_effect=AssertionError("array read"),
        ):
            with self.assertRaisesRegex(ValueError, "preparation split"):
                load_source_case(changed, 0)

    def test_generated_membership_mismatch_precedes_array_loading(self):
        """This test aims to verify that saved role changes fail before generated array loading.

        Test ID: SCD07
        Given: A valid generated snapshot whose training order was reversed.
        When: Replay while numerical loading is deliberately forbidden.
        Expect: An exact membership mismatch is reported.
        Why: Ordered saved identities are authoritative, even with unchanged sets.
        """
        spec = generated_spec(self.root)
        snapshot = load_source_case(spec, 0).snapshot
        snapshot["membership"]["train"].reverse()
        with patch(
            "operatorbench.data.case_data.load_prepared",
            side_effect=AssertionError("array read"),
        ):
            with self.assertRaisesRegex(ValueError, "source membership"):
                load_source_case(spec, 0, expected=snapshot)

    def test_generated_repeated_holdout_remains_supported(self):
        """This test aims to verify that generated repeated holdout remains loadable.

        Test ID: SCD08
        Given: Six generated records with two fixed-test holdout repeats.
        When: Load both repeats through the source-neutral loader.
        Expect: Four training records and the same single test identity in each.
        Why: New external data support must preserve existing experimental policies.
        """
        spec = replace(
            generated_spec(self.root),
            folds=[0, 1],
            split=RepeatedHoldoutConfig(
                n_repeats=2,
                n_val_groups=1,
                n_test_groups=1,
                test_policy="fixed",
                seed=8,
            ),
        )
        first, second = load_source_case(spec, 0), load_source_case(spec, 1)
        self.assertEqual(first.role_count("train"), 4)
        self.assertEqual(first.membership.test, second.membership.test)

    def test_well_probes_only_one_training_trajectory(self):
        """This test aims to verify that a fresh Well case probes one training record.

        Test ID: SCD09
        Given: Native train/valid/test HDF5 files with two trajectories per role.
        When: Assemble the case while observing actual collection reads.
        Expect: Exactly the first training identity is read and all roles stay lazy.
        Why: Setup must not load a large external collection into memory.
        """
        spec = self.well()
        original = WellCollection.read
        calls = []

        def observe(collection, record_id):
            calls.append(record_id)
            return original(collection, record_id)

        with patch.object(WellCollection, "read", observe):
            case = load_source_case(spec, 0)
        self.assertEqual(calls, [case.membership.train[0].record_id])
        self.assertIsNone(case.eager)
        self.assertIsInstance(case.train, TrajectoryDataset)
        self.assertFalse(spec.artifact_path.exists())
        self.assertEqual(case.membership, index_well(spec.source).membership)

    def test_well_replay_reads_no_trajectory_arrays(self):
        """This test aims to verify that Well replay restores layout without probing values.

        Test ID: SCD10
        Given: An indexed Well collection and a saved case snapshot.
        When: Replay while all trajectory reads deliberately fail.
        Expect: The same snapshot and layout return without any trajectory read.
        Why: Every training worker should not repeat layout discovery or normalization.
        """
        spec = self.well()
        initial = load_source_case(spec, 0)
        with patch.object(
            WellCollection, "read", side_effect=AssertionError("trajectory read")
        ):
            case = load_source_case(spec, 0, expected=initial.snapshot)
        self.assertEqual(case.snapshot, initial.snapshot)
        self.assertEqual(case.layout, initial.layout)

    def test_well_extra_native_file_rejects_saved_membership(self):
        """This test aims to verify that Well replay rejects newly added official members.

        Test ID: SCD11
        Given: A snapshot followed by an additional validation HDF5 file.
        When: Replay while trajectory reads deliberately fail.
        Expect: Membership mismatch is reported before reading values.
        Why: Changed directory contents must not silently alter an existing experiment.
        """
        spec = self.well()
        snapshot = load_source_case(spec, 0).snapshot
        write_well(spec.source.data_path / "data" / "valid" / "added.h5", 300)
        with patch.object(
            WellCollection, "read", side_effect=AssertionError("trajectory read")
        ):
            with self.assertRaisesRegex(ValueError, "source membership"):
                load_source_case(spec, 0, expected=snapshot)

    def test_well_trajectory_access_reads_one_and_preserves_values(self):
        """This test aims to verify that SourceCase.trajectory reads one selected Well sample.

        Test ID: SCD12
        Given: A validation fixture with values arange(36)+100 across two samples.
        When: Request validation sample one while observing actual reads.
        Expect: One read returns CPU float32 values 118 through 135 in native order.
        Why: On-demand inspection and batching must preserve sample/frame alignment.
        """
        spec = self.well()
        original = WellCollection.read
        calls = []

        def observe(collection, record_id):
            calls.append(record_id)
            return original(collection, record_id)

        with patch.object(WellCollection, "read", observe):
            case = load_source_case(spec, 0)
            calls.clear()
            actual, static = case.trajectory("val", 1)
        self.assertEqual(calls, [case.membership.val[1].record_id])
        self.assertEqual(actual.device.type, "cpu")
        self.assertEqual(actual.dtype, torch.float32)
        self.assertIsNone(static)
        np.testing.assert_array_equal(
            actual.numpy(), np.arange(118, 136).reshape(3, 2, 3, 1)
        )

    def test_identity_and_count_require_no_value_reads(self):
        """This test aims to verify that SourceCase identity and counts use membership only.

        Test ID: SCD13
        Given: A replayed Well case whose reader deliberately rejects array access.
        When: Query test count and identity index one.
        Expect: Two records and the declared RecordRef/source alias are returned.
        Why: Progress and provenance should not cause unnecessary source reads.
        """
        spec = self.well()
        initial = load_source_case(spec, 0)
        with patch.object(
            WellCollection, "read", side_effect=AssertionError("trajectory read")
        ):
            case = load_source_case(spec, 0, expected=initial.snapshot)
            self.assertEqual(case.role_count("test"), 2)
            self.assertEqual(
                case.identity("test", 1),
                {
                    "index": 1,
                    "record_id": case.membership.test[1].record_id,
                    "group_id": case.membership.test[1].group_id,
                    "source_id": "well-fixture",
                },
            )

    def test_later_well_layout_mismatch_is_rejected_at_access(self):
        """This test aims to verify that lazy access enforces the saved layout.

        Test ID: SCD14
        Given: A valid Well source and a snapshot declaring a different scalar unit.
        When: Replay without probing values and read a validation record.
        Expect: Access reports a trajectory layout mismatch.
        Why: Deferred loading still must enforce saved channel meaning.
        """
        spec = self.well()
        initial = load_source_case(spec, 0)
        snapshot = deepcopy(initial.snapshot)
        snapshot["layout"]["channels"][0]["unit"] = "changed-unit"
        case = load_source_case(spec, 0, expected=snapshot)
        with self.assertRaisesRegex(ValueError, "trajectory layout"):
            case.trajectory("val", 0)

    def test_snapshot_task_change_rejected_before_source_index(self):
        """This test aims to verify that snapshot task changes fail before source discovery.

        Test ID: SCD15
        Given: A valid Well snapshot and a changed requested history.
        When: Replay with index_well deliberately forbidden.
        Expect: A saved task mismatch occurs before indexing files.
        Why: Resuming a different forecasting task must not reuse fitted statistics.
        """
        spec = self.well()
        snapshot = load_source_case(spec, 0).snapshot
        changed = replace(spec, task=replace(spec.task, history=2))
        with patch(
            "operatorbench.data.case_data.index_well",
            side_effect=AssertionError("index"),
        ):
            with self.assertRaisesRegex(ValueError, "saved case task"):
                load_source_case(changed, 0, expected=snapshot)

    def test_snapshot_source_change_rejected_before_source_index(self):
        """This test aims to verify that snapshot source revision changes fail before indexing.

        Test ID: SCD16
        Given: A valid Well snapshot and a changed declared source revision.
        When: Replay with source indexing deliberately forbidden.
        Expect: A saved source mismatch occurs before indexing files.
        Why: Source provenance must remain explicit across resumed stages.
        """
        spec = self.well()
        snapshot = load_source_case(spec, 0).snapshot
        changed = replace(spec, source=replace(spec.source, revision="new"))
        with patch(
            "operatorbench.data.case_data.index_well",
            side_effect=AssertionError("index"),
        ):
            with self.assertRaisesRegex(ValueError, "saved case source"):
                load_source_case(changed, 0, expected=snapshot)

    def test_snapshot_is_json_ready_without_mappingproxy_copy(self):
        """This test aims to verify that generated source metadata serializes without deepcopy.

        Test ID: SCD17
        Given: A GeneratedSourceConfig whose parameters are immutable mappings.
        When: Build and JSON-round-trip the case snapshot.
        Expect: Plain JSON metadata retains all requested parameters and channel names.
        Why: Frozen source declarations must persist without copying unsupported proxies.
        """
        spec = generated_spec(self.root)
        case = load_source_case(spec, 0)
        saved = json.loads(json.dumps(case.snapshot, allow_nan=False))
        self.assertEqual(saved["source"]["parameters"], dict(spec.source.parameters))
        self.assertEqual(saved["layout"]["channels"][0]["field_name"], "state")
        validate_snapshot(spec, 0, saved)

    def test_snapshot_rejects_cross_role_group_overlap(self):
        """This test aims to verify that validate_snapshot rejects overlapping scientific groups.

        Test ID: SCD18
        Given: A valid snapshot with one validation group replaced by a training group.
        When: Validate the supplied snapshot without reading source arrays.
        Expect: FoldMembership rejects the group overlap.
        Why: Persisted role declarations must obey the same scientific separation contract.
        """
        spec = self.well()
        snapshot = load_source_case(spec, 0).snapshot
        snapshot["membership"]["val"][0]["group_id"] = snapshot["membership"]["train"][
            0
        ]["group_id"]
        with self.assertRaisesRegex(ValueError, "group"):
            validate_snapshot(spec, 0, snapshot)

    def test_snapshot_rejects_layout_field_task_mismatch(self):
        """This test aims to verify that validate_snapshot checks selected field meaning.

        Test ID: SCD19
        Given: A state task whose saved channel describes another field.
        When: Validate the snapshot.
        Expect: A saved layout/task mismatch is reported.
        Why: Matching channel counts alone cannot establish physical channel identity.
        """
        spec = self.well()
        snapshot = load_source_case(spec, 0).snapshot
        snapshot["layout"]["channels"][0]["field_name"] = "other"
        with self.assertRaisesRegex(ValueError, "layout.*task"):
            validate_snapshot(spec, 0, snapshot)

    def test_snapshot_rejects_boolean_schema(self):
        """This test aims to verify that validate_snapshot distinguishes bool from schema two.

        Test ID: SCD20
        Given: An otherwise valid snapshot with schema=True.
        When: Validate the snapshot.
        Expect: A schema mismatch is reported.
        Why: Python bool/integer equality must not weaken the persisted format contract.
        """
        spec = self.well()
        snapshot = load_source_case(spec, 0).snapshot
        snapshot["schema"] = True
        with self.assertRaisesRegex(ValueError, "schema"):
            validate_snapshot(spec, 0, snapshot)

    def test_output_below_raw_is_rejected_before_writes(self):
        """This test aims to verify that raw Well descendants cannot receive artifacts.

        Test ID: SCD21
        Given: An output path below the raw collection that does not yet exist.
        When: Load the case with source indexing deliberately forbidden.
        Expect: Path overlap is rejected and no output folder is created.
        Why: Experiment setup must never write into downloaded raw data.
        """
        spec = well_spec(self.root)
        spec = replace(spec, artifact_path=spec.source.data_path / "runs")
        with patch(
            "operatorbench.data.case_data.index_well",
            side_effect=AssertionError("index"),
        ):
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                load_source_case(spec, 0)
        self.assertFalse(spec.artifact_path.exists())

    def test_output_ancestor_of_raw_is_rejected(self):
        """This test aims to verify that output ancestors of raw Well data are rejected.

        Test ID: SCD22
        Given: The artifact location is the parent of the raw collection.
        When: Check actual case paths.
        Expect: Path overlap is reported.
        Why: Experiment directories and raw inputs must remain separate in both directions.
        """
        spec = replace(well_spec(self.root), artifact_path=self.root)
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            check_case_paths(spec)

    def test_output_symlink_into_raw_is_rejected(self):
        """This test aims to verify that symlink aliases cannot bypass raw path separation.

        Test ID: SCD23
        Given: An output parent symlink points to the raw Well directory.
        When: Check an uncreated artifact child below that symlink.
        Expect: Actual path overlap is rejected without creating the child.
        Why: Lexically different paths can still refer to the same raw input tree.
        """
        spec = well_spec(self.root)
        spec.source.data_path.mkdir()
        alias = self.root / "alias"
        alias.symlink_to(spec.source.data_path, target_is_directory=True)
        changed = replace(spec, artifact_path=alias / "outputs")
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            check_case_paths(changed)
        self.assertFalse(changed.artifact_path.exists())

    def test_disjoint_paths_resolve_without_creating_artifacts(self):
        """This test aims to verify that valid path checks resolve output without writes.

        Test ID: SCD24
        Given: Disjoint raw and output paths containing a lexical parent segment.
        When: Check the case paths.
        Expect: The canonical output Path returns and remains absent.
        Why: Coordinators need a safe lock/output location before preparation.
        """
        spec = replace(
            well_spec(self.root), artifact_path=self.root / "child" / ".." / "outputs"
        )
        self.assertEqual(check_case_paths(spec), self.root / "outputs")
        self.assertFalse((self.root / "outputs").exists())

    def test_unselected_fold_rejected_before_io(self):
        """This test aims to verify that loading requires an explicitly selected fold.

        Test ID: SCD25
        Given: A Well case selecting only official assignment zero.
        When: Request fold one.
        Expect: A selected-fold error occurs before source files are accessed.
        Why: Runtime selection must respect the declared experiment campaign.
        """
        with self.assertRaisesRegex(ValueError, "selected"):
            load_source_case(well_spec(self.root), 1)

    def test_trajectory_index_validation_precedes_reads(self):
        """This test aims to verify that SourceCase rejects invalid trajectory index types.

        Test ID: SCD26
        Given: A Well case and boolean, slice and NumPy-integer indices.
        When: Request trajectories with these indices.
        Expect: A Python integer TypeError occurs before any source read.
        Why: Inspection must not interpret booleans or slices as sample identities.
        """
        spec = self.well()
        initial = load_source_case(spec, 0)
        with patch.object(
            WellCollection, "read", side_effect=AssertionError("trajectory read")
        ):
            case = load_source_case(spec, 0, expected=initial.snapshot)
            for index in (True, slice(0, 1), np.int64(0)):
                with (
                    self.subTest(index=index),
                    self.assertRaisesRegex(TypeError, "Python integer"),
                ):
                    case.trajectory("train", index)

    def test_generated_trajectory_returns_eager_storage_view(self):
        """This test aims to verify that generated trajectory access avoids a tensor copy.

        Test ID: SCD27
        Given: An eager generated SourceCase.
        When: Request its first training trajectory.
        Expect: Its storage pointer matches the backing role tensor.
        Why: Plotting or inspection should not duplicate complete eager trajectories.
        """
        case = load_source_case(generated_spec(self.root), 0)
        self.assertEqual(
            case.trajectory("train", 0)[0].data_ptr(),
            case.train.trajectories.data_ptr(),
        )

    def test_generated_multiple_fields_preserve_components(self):
        """This test aims to verify that generated assembly uses selected field/component order.

        Test ID: SCD28
        Given: Saved generated identities whose records contain scalar state and vector fields.
        When: Load the task selecting vector first and state second.
        Expect: Three channels contain vector second=7, vector first=9, then native state.
        Why: Generated and external cases must share the same complete-field adapter contract.
        """
        spec = generated_spec(self.root)
        original = load_source_case(spec, 0)
        records, plan = load_prepared(spec.artifact_path)
        enriched = []
        for record in records:
            state = record.fields["state"]
            vector = Field(
                np.stack((np.full((3, 8, 8), 7.0), np.full((3, 8, 8), 9.0)), axis=-1),
                ("time", "x", "y", "component"),
                coordinates=state.coordinates,
                coordinate_units=state.coordinate_units,
                evolution_axis="time",
                channel_axis="component",
                channel_names=("second", "first"),
            )
            enriched.append(
                Record(
                    record_id=record.record_id,
                    group_id=record.group_id,
                    source_id=record.source_id,
                    fields={"state": state, "vector": vector},
                )
            )
        changed = replace(spec, task=replace(spec.task, fields=("vector", "state")))
        with patch(
            "operatorbench.data.case_data.load_prepared",
            return_value=(tuple(enriched), plan),
        ):
            case = load_source_case(changed, 0)
        self.assertEqual(
            [(item.field_name, item.component) for item in case.layout.channels],
            [("vector", "second"), ("vector", "first"), ("state", "u")],
        )
        values, _ = case.trajectory("train", 0)
        self.assertTrue(torch.all(values[..., 0] == 7))
        self.assertTrue(torch.all(values[..., 1] == 9))
        torch.testing.assert_close(values[..., 2:], original.trajectory("train", 0)[0])

    def test_snapshot_rejects_unknown_top_level_keys(self):
        """This test aims to verify that validate_snapshot rejects unknown format keys.

        Test ID: SCD29
        Given: A valid Well snapshot with an extra undeclared top-level key.
        When: Validate the snapshot.
        Expect: A case snapshot key error occurs.
        Why: Resume must not silently discard unsupported provenance declarations.
        """
        spec = self.well()
        snapshot = load_source_case(spec, 0).snapshot
        snapshot["unknown"] = 1
        with self.assertRaisesRegex(ValueError, "case snapshot"):
            validate_snapshot(spec, 0, snapshot)

    def test_worker_count_validation_precedes_preparation(self):
        """This test aims to verify that load_source_case requires a positive worker count.

        Test ID: SCD30
        Given: A missing generated preparation and invalid boolean, zero, float or negative workers.
        When: Attempt loading each request.
        Expect: A worker-count error occurs and preparation remains absent.
        Why: Invalid execution settings must fail before generating or writing data.
        """
        spec = generated_spec(self.root)
        for workers in (True, 0, 1.5, -1):
            with (
                self.subTest(workers=workers),
                self.assertRaisesRegex(ValueError, "workers"),
            ):
                load_source_case(spec, 0, workers=workers)
        self.assertFalse(spec.artifact_path.exists())

    def test_saved_layout_frame_count_matches_task(self):
        """This test aims to verify that validate_snapshot checks selected frame count.

        Test ID: SCD31
        Given: A three-frame task whose saved layout claims four time frames.
        When: Validate the snapshot.
        Expect: A saved layout/task mismatch is reported.
        Why: Shape metadata must not change the saved forecasting horizon.
        """
        spec = self.well()
        snapshot = load_source_case(spec, 0).snapshot
        snapshot["layout"]["shape"][0] = 4
        with self.assertRaisesRegex(ValueError, "layout.*task"):
            validate_snapshot(spec, 0, snapshot)


if __name__ == "__main__":
    unittest.main()
