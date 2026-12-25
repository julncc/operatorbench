"""Check explicit static conditioning from scientific records through batches."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from datum.records import Field, Record
from datum.preparation import load_prepared
from operatorbench.data.batches import (
    TrajectoryLayout,
    make_loaders,
    make_trajectory_loaders,
)
from operatorbench.data.case_data import load_source_case
from operatorbench.data.containers import CaseData, RoleData
from operatorbench.data.data_config import ForecastConfig, parse_case_config
from operatorbench.data.trajectories import Channel, TrajectoryDataset, adapt_record

from test_case_data import generated_spec


def task(**changes):
    options = dict(fields=("state",), history=1, frames=3, static_fields=("mask",))
    options.update(changes)
    return ForecastConfig(**options)


def static_field(**changes):
    options = dict(
        values=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint8),
        axes=("x", "y"),
        coordinates={"x": np.array([2, 4]), "y": np.array([1, 3, 6])},
        coordinate_units={"x": "m", "y": "m"},
        metadata={"geometry": "fixed"},
    )
    options.update(changes)
    return Field(**options)


def record(number=0, **extra_fields):
    values = (np.arange(18).reshape(3, 2, 3) + number * 100).astype(np.float32)
    state = Field(
        values,
        ("time", "x", "y"),
        evolution_axis="time",
        coordinates={
            "time": np.array([0.0, 1.0, 2.0]),
            "x": np.array([2, 4]),
            "y": np.array([1, 3, 6]),
        },
        coordinate_units={"time": "s", "x": "m", "y": "m"},
    )
    fields = {"state": state, "mask": static_field()}
    fields.update(extra_fields)
    return Record(
        record_id=f"record-{number}",
        group_id=f"group-{number}",
        source_id="fixture",
        fields=fields,
    )


def roles(forecast=None, records=None):
    forecast = task() if forecast is None else forecast
    records = [record(number) for number in range(3)] if records is None else records
    by_id = {item.record_id: item for item in records}
    reader = Mock(side_effect=by_id.__getitem__)
    datasets = {
        name: TrajectoryDataset((item.ref,), reader, forecast)
        for name, item in zip(("train", "val", "test"), records)
    }
    layout = TrajectoryLayout.from_trajectory(adapt_record(records[0], forecast))
    return datasets, reader, layout


def lazy_loaders(datasets, layout):
    return make_trajectory_loaders(
        **datasets, layout=layout, batch_size=1, workers=0, seed=11
    )


def eager_case():
    converted = {}
    for number, role in enumerate(("train", "val", "test")):
        item = record(number)
        adapted = adapt_record(item, task())
        converted[role] = RoleData(
            trajectories=torch.from_numpy(adapted.values).unsqueeze(0),
            record_ids=(item.record_id,),
            group_ids=(item.group_id,),
            source_ids=(item.source_id,),
            static_fields=torch.from_numpy(adapted.static_values).unsqueeze(0),
        )
    return CaseData(
        "fixture",
        Path("/fixture"),
        0,
        **converted,
        times=np.array([0.0, 1.0, 2.0]),
        history=1,
    )


class StaticConfigTests(unittest.TestCase):
    def test_default_has_no_static_fields(self):
        """This test aims to verify that ForecastConfig defaults to no conditioning.

        Test ID: STD01
        Given: Only state, history and frames are declared.
        When: Construct ForecastConfig.
        Expect: static_fields is empty.
        Why: Existing generated configurations retain their model inputs.
        """
        self.assertEqual(
            ForecastConfig(fields=("state",), history=1, frames=3).static_fields, ()
        )

    def test_static_field_order_is_owned(self):
        """This test aims to verify that ForecastConfig copies ordered static selections.

        Test ID: STD02
        Given: A caller list selects mask then coefficient.
        When: Construct a task and mutate the list.
        Expect: The original ordered tuple remains.
        Why: Caller mutation cannot change conditioning channel identities.
        """
        names = ["mask", "coefficient"]
        result = task(static_fields=names)
        names.reverse()
        self.assertEqual(result.static_fields, ("mask", "coefficient"))

    def test_static_selection_requires_an_ordered_sequence(self):
        """This test aims to verify that ForecastConfig requires ordered static selections.

        Test ID: STD03
        Given: Scalar, unordered or absent static selections.
        When: Construct each task.
        Expect: TypeError rejects the declaration.
        Why: Channel meaning requires an explicit unambiguous selection.
        """
        for names in ("mask", {"mask"}, None):
            with self.subTest(names=names), self.assertRaises(TypeError):
                task(static_fields=names)

    def test_static_and_forecast_fields_are_disjoint(self):
        """This test aims to verify that ForecastConfig rejects overlapping static targets.

        Test ID: STD04
        Given: State is both forecast and static.
        When: Construct a task.
        Expect: ValueError reports overlap.
        Why: A field cannot both evolve and remain fixed during rollout.
        """
        with self.assertRaisesRegex(ValueError, "overlap"):
            task(static_fields=("state",))

    def test_parser_keeps_static_fields_for_generated_sources(self):
        """This test aims to verify that parse_case_config accepts explicit static fields.

        Test ID: STD05
        Given: A generated source selects a mask as static conditioning.
        When: Parse its case declaration.
        Expect: The task retains mask separately from state.
        Why: Conditioning is a shared record contract independent of source provider.
        """
        request = {
            "name": "generated",
            "artifact_path": "/experiment/output",
            "source": {
                "kind": "generated",
                "provider": "datum",
                "source_id": "fixture",
                "problem": "controlled_diffusion",
                "n_records": 3,
                "generation_seed": 1,
            },
            "split": {"policy": "group_kfold", "n_splits": 3, "seed": 1},
            "folds": [0],
            "task": {
                "fields": ["state"],
                "history": 1,
                "frames": 3,
                "static_fields": ["mask"],
            },
        }
        self.assertEqual(parse_case_config(request).task.static_fields, ("mask",))


class StaticAdapterTests(unittest.TestCase):
    def test_scalar_static_axes_are_packed_by_name(self):
        """This test aims to verify that adapt_record packs static axes by physical names.

        Test ID: STD06
        Given: A mask is stored in y,x order on a rectangular grid.
        When: Adapt it as conditioning.
        Expect: The x,y,channel array equals [[0,1,2],[3,4,5]].
        Why: Native storage order must not rotate conditioning geometry.
        """
        mask = static_field(values=np.arange(6).reshape(2, 3).T, axes=("y", "x"))
        result = adapt_record(record(mask=mask), task())
        np.testing.assert_array_equal(
            result.static_values[..., 0], [[0, 1, 2], [3, 4, 5]]
        )
        self.assertEqual(result.static_values.shape, (2, 3, 1))

    def test_static_field_and_component_order_are_explicit(self):
        """This test aims to verify that adapt_record preserves static component ordering.

        Test ID: STD07
        Given: Vector coefficients declare z,x before a scalar mask.
        When: Select coefficient then mask.
        Expect: Values and units follow z,x,mask without alphabetization.
        Why: The model input must match declared scientific channel meaning.
        """
        coefficient = static_field(
            values=np.stack((np.full((2, 3), 8.0), np.full((2, 3), 4.0))),
            axes=("component", "x", "y"),
            channel_axis="component",
            channel_names=("z", "x"),
            channel_units=("m", None),
        )
        result = adapt_record(
            record(coefficient=coefficient), task(static_fields=("coefficient", "mask"))
        )
        self.assertEqual(
            result.static_channels,
            (
                Channel("coefficient", "z", "m"),
                Channel("coefficient", "x", None),
                Channel("mask", None, None),
            ),
        )
        np.testing.assert_array_equal(result.static_values[1, 2], [8, 4, 5])

    def test_static_storage_is_owned_without_temporal_repetition(self):
        """This test aims to verify that adapt_record owns one copy of static spatial fields.

        Test ID: STD08
        Given: A source mask and two independently adapted trajectories.
        When: Modify one returned static array.
        Expect: The source and other adaptation remain unchanged with float32 C storage.
        Why: Geometry should occupy one spatial array and preserve record ownership.
        """
        source = record()
        first, second = adapt_record(source, task()), adapt_record(source, task())
        first.static_values[0, 0, 0] = 99
        self.assertEqual(second.static_values[0, 0, 0], 0)
        self.assertEqual(source.fields["mask"].values[0, 0], 0)
        self.assertEqual(first.static_values.nbytes, 2 * 3 * 4)
        self.assertEqual(first.static_values.dtype, np.float32)
        self.assertTrue(first.static_values.flags.c_contiguous)

    def test_static_conditioning_does_not_change_forecast_values(self):
        """This test aims to verify that adapt_record keeps static channels outside targets.

        Test ID: STD09
        Given: The same dynamic state adapted with and without a mask.
        When: Compare dynamic arrays and selected targets.
        Expect: Values, context, targets and forecast channels agree exactly.
        Why: Geometry must never become a predicted output.
        """
        source = record()
        plain, conditioned = adapt_record(source, task(static_fields=())), adapt_record(
            source, task()
        )
        for name in ("values", "context", "targets"):
            np.testing.assert_array_equal(
                getattr(plain, name), getattr(conditioned, name)
            )
        self.assertEqual(plain.channels, conditioned.channels)
        self.assertEqual(plain.static_values.shape, (2, 3, 0))

    def test_static_metadata_is_retained(self):
        """This test aims to verify that adapt_record preserves selected static metadata.

        Test ID: STD10
        Given: Mask metadata declares fixed geometry.
        When: Select the mask as conditioning.
        Expect: Its immutable metadata remains available.
        Why: Packing must retain source declarations without interpreting boundaries.
        """
        result = adapt_record(record(), task())
        self.assertEqual(result.field_metadata["mask"]["geometry"], "fixed")
        with self.assertRaises(TypeError):
            result.field_metadata["mask"]["geometry"] = "changed"

    def test_missing_static_field_reports_record_and_name(self):
        """This test aims to verify that adapt_record reports absent conditioning fields.

        Test ID: STD11
        Given: A task requests missing coefficient.
        When: Adapt record-0.
        Expect: ValueError names record-0 and coefficient.
        Why: Missing geometry must not be silently omitted.
        """
        with self.assertRaisesRegex(ValueError, "record-0.*coefficient.*missing"):
            adapt_record(record(), task(static_fields=("coefficient",)))

    def test_static_field_cannot_evolve(self):
        """This test aims to verify that adapt_record rejects evolving conditioning fields.

        Test ID: STD12
        Given: A field declared static uses the state trajectory.
        When: Adapt it as coefficient.
        Expect: ValueError identifies its evolution axis.
        Why: Future observations cannot leak into fixed model inputs.
        """
        with self.assertRaisesRegex(ValueError, "evolution axis"):
            adapt_record(
                record(coefficient=record().fields["state"]),
                task(static_fields=("coefficient",)),
            )

    def test_static_fields_require_complete_spatial_axes(self):
        """This test aims to verify that adapt_record rejects incomplete static geometry.

        Test ID: STD13
        Given: A static field varies only in x.
        When: Request it as the mask.
        Expect: ValueError requires exactly x and y.
        Why: Undeclared broadcasting would invent a spatial interpretation.
        """
        mask = Field(np.ones(2), ("x",), coordinates={"x": np.array([2, 4])})
        with self.assertRaisesRegex(ValueError, "exactly x, y"):
            adapt_record(record(mask=mask), task())

    def test_static_coordinates_must_match_dynamic_grid(self):
        """This test aims to verify that adapt_record compares static spatial coordinates.

        Test ID: STD14
        Given: The mask x coordinates differ from the forecast grid.
        When: Adapt it as conditioning.
        Expect: ValueError names the mismatched x coordinates.
        Why: Matching shapes alone cannot align physical geometry.
        """
        mask = static_field(
            coordinates={"x": np.array([2, 5]), "y": np.array([1, 3, 6])}
        )
        with self.assertRaisesRegex(ValueError, "mismatched 'x' coordinates"):
            adapt_record(record(mask=mask), task())

    def test_static_coordinate_units_must_match_dynamic_grid(self):
        """This test aims to verify that adapt_record compares static coordinate units.

        Test ID: STD15
        Given: The mask declares centimeters while state declares meters.
        When: Adapt it as conditioning.
        Expect: ValueError names coordinate units.
        Why: Equal coordinate numbers with different units are not the same grid.
        """
        with self.assertRaisesRegex(ValueError, "coordinate units"):
            adapt_record(
                record(mask=static_field(coordinate_units={"x": "cm", "y": "m"})),
                task(),
            )

    def test_static_float32_overflow_is_rejected(self):
        """This test aims to verify that adapt_record rejects static float32 overflow.

        Test ID: STD16
        Given: A finite float64 mask contains 1e100.
        When: Pack it into model float32 inputs.
        Expect: ValueError identifies mask and float32 finiteness.
        Why: Source precision conversion must not introduce infinite model inputs.
        """
        mask = static_field(values=np.full((2, 3), 1e100))
        with self.assertRaisesRegex(ValueError, "mask.*finite in float32"):
            adapt_record(record(mask=mask), task())


class StaticBatchTests(unittest.TestCase):
    def test_layout_owns_static_channel_descriptions(self):
        """This test aims to verify that TrajectoryLayout copies static channel metadata.

        Test ID: STD17
        Given: A caller-owned list describes a scalar mask.
        When: Construct the layout and clear that list.
        Expect: The layout still describes mask and dynamic shape is unchanged.
        Why: Replay metadata must not depend on later caller mutation.
        """
        channels = [Channel("mask", None, None)]
        layout = TrajectoryLayout(
            (3, 2, 3, 1), (Channel("state", None, None),), ("s", "m", "m"), channels
        )
        channels.clear()
        self.assertEqual(layout.static_channels, (Channel("mask", None, None),))
        self.assertEqual(layout.shape, (3, 2, 3, 1))

    def test_layout_rejects_static_forecast_field_overlap(self):
        """This test aims to verify that TrajectoryLayout rejects overlapping field roles.

        Test ID: STD18
        Given: State appears in dynamic and static channel declarations.
        When: Construct the layout.
        Expect: ValueError reports overlap.
        Why: Shape metadata must preserve distinct fixed and predicted fields.
        """
        with self.assertRaisesRegex(ValueError, "overlap"):
            TrajectoryLayout(
                (3, 2, 3, 1),
                (Channel("state", None, None),),
                (None, None, None),
                (Channel("state", "x", None),),
            )

    def test_lazy_batch_carries_one_static_array_per_sample(self):
        """This test aims to verify that lazy batches append static inputs separately.

        Test ID: STD19
        Given: Three role-separated records with one static mask.
        When: Read a validation batch.
        Expect: Dynamic shapes are unchanged and static has shape 1,2,3,1.
        Why: The model needs geometry once per sample without target duplication.
        """
        datasets, reader, layout = roles()
        loaders = lazy_loaders(datasets, layout)
        reader.assert_not_called()
        context, targets, static = next(iter(loaders.val))
        self.assertEqual(tuple(context.shape), (1, 1, 2, 3, 1))
        self.assertEqual(tuple(targets.shape), (1, 2, 2, 3, 1))
        self.assertEqual(tuple(static.shape), (1, 2, 3, 1))
        torch.testing.assert_close(
            static[0, ..., 0], torch.arange(6, dtype=torch.float32).reshape(2, 3)
        )
        reader.assert_called_once_with("record-1")

    def test_unconditioned_lazy_batches_keep_pairs(self):
        """This test aims to verify that lazy batches preserve pairs without static fields.

        Test ID: STD20
        Given: A task selects only dynamic state.
        When: Read its validation loader.
        Expect: The batch contains context and targets only.
        Why: Existing generated and external training contracts remain usable.
        """
        datasets, _, layout = roles(task(static_fields=()))
        self.assertEqual(len(next(iter(lazy_loaders(datasets, layout).val))), 2)

    def test_static_layout_order_is_checked_before_io(self):
        """This test aims to verify that lazy loaders validate declared static selections.

        Test ID: STD21
        Given: The task requests mask but the layout describes coefficient.
        When: Construct loaders.
        Expect: ValueError occurs before the reader is called.
        Why: Invalid channel declarations should fail before expensive source reads.
        """
        datasets, reader, layout = roles()
        bad = replace(layout, static_channels=(Channel("coefficient", None, None),))
        with self.assertRaisesRegex(ValueError, "static field order"):
            lazy_loaders(datasets, bad)
        reader.assert_not_called()

    def test_later_static_channel_units_must_match_layout(self):
        """This test aims to verify that lazy batches validate each static channel identity.

        Test ID: STD22
        Given: Validation declares mask unit 1 while training leaves it unknown.
        When: Read validation.
        Expect: ValueError names static channels.
        Why: A later record cannot change input units silently.
        """
        datasets, _, layout = roles(
            records=[record(0), record(1, mask=static_field(unit="1")), record(2)]
        )
        with self.assertRaisesRegex(ValueError, "static channels"):
            next(iter(lazy_loaders(datasets, layout).val))

    def test_layout_extraction_does_not_scan_values(self):
        """This test aims to verify that TrajectoryLayout reads only static metadata.

        Test ID: STD23
        Given: An already validated adapted trajectory and disabled NumPy isfinite.
        When: Extract its layout.
        Expect: Static channels are retained without any numeric scan.
        Why: Batch schema checks must not repeat expensive per-value validation.
        """
        adapted = adapt_record(record(), task())
        with patch("numpy.isfinite", side_effect=AssertionError("unexpected scan")):
            layout = TrajectoryLayout.from_trajectory(adapted)
        self.assertEqual(layout.static_channels, (Channel("mask", None, None),))

    def test_eager_batches_carry_static_inputs(self):
        """This test aims to verify that eager batching supplies fixed spatial inputs.

        Test ID: STD24
        Given: An eager case contains one mask per record.
        When: Read a validation batch.
        Expect: Its third tensor exactly equals the saved mask.
        Why: Generated and external records share the conditioning contract.
        """
        case = eager_case()
        batch = next(iter(make_loaders(case, batch_size=1, workers=0, seed=11).val))
        torch.testing.assert_close(batch[2], case.val.static_fields)

    def test_eager_static_grid_matches_trajectories(self):
        """This test aims to verify that eager loaders reject mismatched static grids.

        Test ID: STD25
        Given: Validation static fields have swapped spatial dimensions.
        When: Construct loaders.
        Expect: ValueError reports the static grid mismatch.
        Why: Conditioning tensors must match their trajectory pixels.
        """
        case = eager_case()
        case = replace(
            case,
            val=replace(case.val, static_fields=case.val.static_fields.transpose(1, 2)),
        )
        with self.assertRaisesRegex(ValueError, "static fields must match"):
            make_loaders(case, batch_size=1, workers=0, seed=11)

    def test_eager_static_channel_counts_match_between_roles(self):
        """This test aims to verify that eager loaders require conditioning in every role.

        Test ID: STD26
        Given: Training has a mask but validation has no conditioning.
        When: Construct loaders.
        Expect: ValueError reports differing static channel counts.
        Why: One model input schema must apply during training and evaluation.
        """
        case = eager_case()
        case = replace(case, val=replace(case.val, static_fields=None))
        with self.assertRaisesRegex(ValueError, "matching channel counts"):
            make_loaders(case, batch_size=1, workers=0, seed=11)

    def test_generated_source_case_preserves_static_role_arrays(self):
        """This test aims to verify that load_source_case retains generated static fields.

        Test ID: STD27
        Given: A prepared diffusion collection is enriched with record-specific masks.
        When: Load its saved fold with mask conditioning through the shared adapter.
        Expect: Every role preserves the exact mask and trajectory access shares tensor storage.
        Why: Generated experiments need the same fixed-input contract as external data.
        """
        with tempfile.TemporaryDirectory(
            prefix="operatorbench-generated-static-"
        ) as directory:
            spec = generated_spec(Path(directory))
            load_source_case(spec, 0)
            records, plan = load_prepared(spec.artifact_path)
            enriched, expected_masks = [], {}
            for number, item in enumerate(records):
                state = item.fields["state"]
                coordinates = {axis: state.coordinates[axis] for axis in ("x", "y")}
                mask_values = (
                    np.arange(64, dtype=np.float32).reshape(8, 8) + 100 * number
                )
                mask = Field(
                    mask_values,
                    ("x", "y"),
                    coordinates=coordinates,
                    coordinate_units={
                        axis: state.coordinate_units.get(axis) for axis in ("x", "y")
                    },
                )
                enriched.append(
                    Record(
                        record_id=item.record_id,
                        group_id=item.group_id,
                        source_id=item.source_id,
                        fields={**item.fields, "mask": mask},
                        provenance=item.provenance,
                    )
                )
                expected_masks[item.record_id] = mask_values
            spec = replace(spec, task=replace(spec.task, static_fields=("mask",)))
            with patch(
                "operatorbench.data.case_data.load_prepared",
                return_value=(enriched, plan),
            ):
                case = load_source_case(spec, 0)
            for role in ("train", "val", "test"):
                data = getattr(case, role)
                for index, reference in enumerate(getattr(case.membership, role)):
                    values, static = case.trajectory(role, index)
                    np.testing.assert_array_equal(
                        static[..., 0].numpy(), expected_masks[reference.record_id]
                    )
                    self.assertEqual(
                        values.data_ptr(), data.trajectories[index].data_ptr()
                    )
                    self.assertEqual(
                        static.data_ptr(), data.static_fields[index].data_ptr()
                    )


class AdditionalStaticDeclarationTests(unittest.TestCase):
    def test_static_selection_requires_distinct_names(self):
        """This test aims to verify that ForecastConfig rejects duplicate static names.

        Test ID: STD28
        Given: Mask is selected twice.
        When: Construct ForecastConfig.
        Expect: ValueError reports unique names.
        Why: Duplicate inputs must not silently alter the model channel count.
        """
        with self.assertRaisesRegex(ValueError, "unique names"):
            task(static_fields=("mask", "mask"))

    def test_static_selection_requires_nonblank_names(self):
        """This test aims to verify that ForecastConfig rejects blank static names.

        Test ID: STD29
        Given: A static selection contains whitespace.
        When: Construct ForecastConfig.
        Expect: ValueError reports a blank name.
        Why: Input channels need meaningful scientific identifiers.
        """
        with self.assertRaisesRegex(ValueError, "blank"):
            task(static_fields=(" ",))

    def test_well_parser_preserves_explicit_nonfinite_policy(self):
        """This test aims to verify that parse_case_config preserves Well numeric policy.

        Test ID: STD30
        Given: A Helmholtz source explicitly declares nan_to_num and mask conditioning.
        When: Parse the source case.
        Expect: Both declarations are retained.
        Why: Source cleaning must be explicit and replayable alongside model inputs.
        """
        request = {
            "name": "well",
            "artifact_path": "/experiment/output",
            "source": {
                "kind": "external",
                "provider": "the_well",
                "source_id": "fixture",
                "dataset_id": "release",
                "dataset_name": "helmholtz_staircase",
                "data_path": "/experiment/raw",
                "nonfinite_policy": "nan_to_num",
            },
            "split": {"policy": "official"},
            "folds": [0],
            "task": {
                "fields": ["pressure_re", "pressure_im"],
                "history": 1,
                "frames": 3,
                "static_fields": ["mask"],
            },
        }
        result = parse_case_config(request)
        self.assertEqual(result.source.nonfinite_policy, "nan_to_num")
        self.assertEqual(result.task.static_fields, ("mask",))


if __name__ == "__main__":
    unittest.main()
