"""Scientific packing and on-demand reads checked without training dependencies."""

from dataclasses import FrozenInstanceError
from pathlib import Path
import subprocess
import sys
import tempfile
from textwrap import dedent
import unittest
from unittest.mock import Mock

import numpy as np

from datum.config import GeneratedSourceConfig, WellSourceConfig
from datum.preparation import (
    GroupKFoldConfig,
    RepeatedHoldoutConfig,
    load_prepared,
    prepare_generated,
)
from datum.records import Field, Record
from datum.sources.well import index_well
from datum.splits import RecordRef
from operatorbench.data.data_config import ForecastConfig
from operatorbench.data.trajectories import Channel, TrajectoryDataset, adapt_record

try:
    import h5py
except ModuleNotFoundError as error:
    if error.name != "h5py":
        raise
    h5py = None


def scalar_field(*, times=None, x=None, y=None, offset=0, **options):
    """Build an asymmetric field whose value identifies time and spatial indices."""
    times = np.array([0.5, 0.75, 1.5, 2.5]) if times is None else times
    x = np.array([-2, 3], dtype=np.int16) if x is None else x
    y = np.array([8, 4, -1], dtype=np.float32) if y is None else y
    values = np.empty((len(times), len(x), len(y)), dtype=np.float64)
    for t in range(len(times)):
        for i in range(len(x)):
            for j in range(len(y)):
                values[t, i, j] = offset + 100 * t + 10 * i + j
    return Field(
        values,
        ("time", "x", "y"),
        evolution_axis="time",
        coordinates={"time": times, "x": x, "y": y},
        **options,
    )


def record_with(fields=None, *, record_id="record-a", group_id="group-a", **options):
    """Give fields an explicit source identity and ordinary provenance."""
    return Record(
        record_id=record_id,
        group_id=group_id,
        source_id="fixture-source",
        fields={"state": scalar_field()} if fields is None else fields,
        **options,
    )


def forecast(*fields, history=1, frames=3):
    return ForecastConfig(fields=fields or ("state",), history=history, frames=frames)


class AdapterTests(unittest.TestCase):
    def test_scalar_values_follow_named_axes(self):
        """This test aims to verify that adapt_record packs scalar axes by their names.

        Test ID: TRJ01
        Given: A rectangular field stored as y,time,x with index-encoded values.
        When: Adapt its first three frames.
        Expect: Every time,x,y,channel position equals 100*time + 10*x + y.
        Why: Independent index values detect accidental axis swaps on rectangles.
        """
        native = scalar_field()
        field = Field(
            native.values.transpose(2, 0, 1),
            ("y", "time", "x"),
            evolution_axis="time",
            coordinates=native.coordinates,
        )
        result = adapt_record(record_with({"state": field}), forecast())
        expected = np.empty((3, 2, 3, 1), dtype=np.float32)
        for t in range(3):
            for x in range(2):
                for y in range(3):
                    expected[t, x, y, 0] = 100 * t + 10 * x + y
        np.testing.assert_array_equal(result.values, expected)

    def test_requested_field_and_native_component_order(self):
        """This test aims to verify that adapt_record preserves field and component order.

        Test ID: TRJ02
        Given: Velocity stores z then x components before time, and density is scalar.
        When: Select velocity followed by density.
        Expect: Channels contain velocity-z, velocity-x, density with their declared units.
        Why: Packing must not alphabetize, select only one component or lose unknown units.
        """
        base = scalar_field()
        values = np.stack((base.values + 1000, base.values + 2000), axis=0)
        velocity = Field(
            values,
            ("component", "time", "x", "y"),
            evolution_axis="time",
            channel_axis="component",
            channel_names=("z", "x"),
            channel_units=("m/s", None),
            coordinates=base.coordinates,
        )
        density = scalar_field(unit="kg/m3")
        result = adapt_record(
            record_with({"density": density, "velocity": velocity}),
            forecast("velocity", "density"),
        )
        self.assertEqual(
            result.channels,
            (
                Channel("velocity", "z", "m/s"),
                Channel("velocity", "x", None),
                Channel("density", None, "kg/m3"),
            ),
        )
        for t in range(3):
            for x in range(2):
                for y in range(3):
                    value = 100 * t + 10 * x + y
                    np.testing.assert_array_equal(
                        result.values[t, x, y], [value + 1000, value + 2000, value]
                    )

    def test_uniform_vector_unit_applies_to_each_component(self):
        """This test aims to verify that adapt_record carries a shared vector unit.

        Test ID: TRJ03
        Given: A two-component field declares unit m/s and no component-specific units.
        When: Adapt the vector field.
        Expect: Both output channel descriptions retain m/s.
        Why: A known common unit must not become unknown during channel packing.
        """
        base = scalar_field()
        field = Field(
            np.stack((base.values, -base.values), axis=-1),
            ("time", "x", "y", "vector"),
            evolution_axis="time",
            channel_axis="vector",
            channel_names=("x", "y"),
            unit="m/s",
            coordinates=base.coordinates,
        )
        result = adapt_record(record_with({"state": field}), forecast())
        self.assertEqual(
            result.channels,
            (
                Channel("state", "x", "m/s"),
                Channel("state", "y", "m/s"),
            ),
        )

    def test_unknown_scalar_and_coordinate_units_remain_unknown(self):
        """This test aims to verify that adapt_record does not invent physical units.

        Test ID: TRJ04
        Given: A scalar field has no value or coordinate units.
        When: Adapt the field.
        Expect: Its scalar channel unit and all three coordinate units are None.
        Why: Field names and numerical coordinates do not establish physical units.
        """
        result = adapt_record(record_with(), forecast())
        self.assertEqual(result.channels, (Channel("state", None, None),))
        self.assertEqual(
            dict(result.coordinate_units), {"time": None, "x": None, "y": None}
        )

    def test_coordinates_preserve_physical_values_and_precision(self):
        """This test aims to verify that adapt_record preserves selected physical coordinates.

        Test ID: TRJ05
        Given: Uneven float64 times, integer x and descending float32 y coordinates.
        When: Adapt three stored frames with declared seconds and meters.
        Expect: The exact time prefix, spatial ordering, dtypes and units are retained.
        Why: Adapter selection must not invent cadence, shift time or reorder spatial points.
        """
        record = record_with(
            {"state": scalar_field(coordinate_units={"time": "s", "x": "m", "y": "m"})}
        )
        result = adapt_record(record, forecast())
        np.testing.assert_array_equal(result.times, [0.5, 0.75, 1.5])
        np.testing.assert_array_equal(result.x, [-2, 3])
        np.testing.assert_array_equal(result.y, [8, 4, -1])
        self.assertEqual(
            (result.times.dtype, result.x.dtype, result.y.dtype),
            (np.dtype("float64"), np.dtype("int16"), np.dtype("float32")),
        )
        self.assertEqual(
            dict(result.coordinate_units), {"time": "s", "x": "m", "y": "m"}
        )

    def test_context_and_targets_use_the_selected_frame_prefix(self):
        """This test aims to verify that adapt_record separates selected context and targets.

        Test ID: TRJ06
        Given: Four stored frames with history two and total selected frames three.
        When: Adapt the trajectory and inspect context and targets.
        Expect: Context starts with values zero and 100, targets contain only frame 200.
        Why: History and total frames must not be confused with prediction length.
        """
        result = adapt_record(record_with(), forecast(history=2))
        self.assertEqual(result.history, 2)
        self.assertEqual(result.context.shape, (2, 2, 3, 1))
        self.assertEqual(result.targets.shape, (1, 2, 3, 1))
        np.testing.assert_array_equal(result.context[:, 0, 0, 0], [0, 100])
        np.testing.assert_array_equal(result.targets[:, 0, 0, 0], [200])
        self.assertTrue(np.shares_memory(result.context, result.values))
        self.assertTrue(np.shares_memory(result.targets, result.values))

    def test_output_arrays_own_independent_storage(self):
        """This test aims to verify that adapt_record owns its packed arrays and coordinates.

        Test ID: TRJ07
        Given: An immutable source field with float64 scientific values.
        When: Adapt it twice and mutate the first result's values and coordinates.
        Expect: Output is owned contiguous float32, and source and second result are unchanged.
        Why: Consumer transforms must not corrupt scientific records or another dataset read.
        """
        record = record_with()
        first = adapt_record(record, forecast())
        second = adapt_record(record, forecast())
        self.assertEqual(first.values.dtype, np.dtype("float32"))
        self.assertTrue(first.values.flags.c_contiguous)
        self.assertTrue(first.values.flags.owndata)
        for name in ("values", "times", "x", "y"):
            left, right = getattr(first, name), getattr(second, name)
            self.assertFalse(np.shares_memory(left, right))
            left.flat[0] = -99
            self.assertNotEqual(right.flat[0], -99)
        self.assertEqual(record.fields["state"].values[0, 0, 0], 0)
        np.testing.assert_array_equal(
            record.fields["state"].coordinates["time"], [0.5, 0.75, 1.5, 2.5]
        )

    def test_identity_and_original_provenance_are_retained(self):
        """This test aims to verify that adapt_record retains scientific identity and provenance.

        Test ID: TRJ08
        Given: A record names a source, group and native valid split with nested provenance.
        When: Adapt the selected field.
        Expect: The same reference, source ID and immutable provenance mapping remain available.
        Why: Data transformations must preserve the evidence used to audit official membership.
        """
        record = record_with(
            provenance={"official_split": "valid", "nested": {"seed": 7}}
        )
        result = adapt_record(record, forecast())
        self.assertEqual(result.ref, record.ref)
        self.assertEqual(result.source_id, "fixture-source")
        self.assertIs(result.provenance, record.provenance)
        with self.assertRaises(TypeError):
            result.provenance["official_split"] = "train"
        with self.assertRaises(FrozenInstanceError):
            result.ref = RecordRef("other", "other")

    def test_selected_field_metadata_remains_available(self):
        """This test aims to verify that adapt_record preserves selected field metadata.

        Test ID: TRJ09
        Given: State declares boundary metadata and an unselected field has unrelated metadata.
        When: Adapt state alone.
        Expect: Only state's existing immutable metadata appears in field_metadata.
        Why: Later boundary work needs the original declarations without retaining source arrays.
        """
        state = scalar_field(metadata={"boundary": {"x": "periodic"}})
        record = record_with(
            {"state": state, "unused": scalar_field(metadata={"other": 1})}
        )
        result = adapt_record(record, forecast())
        self.assertEqual(tuple(result.field_metadata), ("state",))
        self.assertIs(result.field_metadata["state"], state.metadata)
        with self.assertRaises(TypeError):
            result.field_metadata["extra"] = {}

    def test_record_argument_requires_a_record(self):
        """This test aims to verify that adapt_record rejects non-Record inputs.

        Test ID: TRJ10
        Given: None, a field and a mapping that resembles record data.
        When: Pass each value to adapt_record.
        Expect: TypeError rejects each input.
        Why: Structural guesses bypass Datum's validated scientific record contract.
        """
        for value in (None, scalar_field(), {"fields": {"state": scalar_field()}}):
            with self.subTest(value=type(value).__name__), self.assertRaises(TypeError):
                adapt_record(value, forecast())

    def test_task_argument_requires_a_forecast_config(self):
        """This test aims to verify that adapt_record requires a validated ForecastConfig.

        Test ID: TRJ11
        Given: None and a mapping with forecast-looking values.
        When: Adapt a record with each task.
        Expect: TypeError rejects the task before field packing.
        Why: Frame and field selection must use the shared validated task declaration.
        """
        for task in (None, {"fields": ["state"], "history": 1, "frames": 3}):
            with self.subTest(task=task), self.assertRaises(TypeError):
                adapt_record(record_with(), task)

    def test_missing_selected_field_is_not_ignored(self):
        """This test aims to verify that adapt_record rejects absent selected fields.

        Test ID: TRJ12
        Given: A record contains state but the task also requests pressure.
        When: Adapt the requested fields.
        Expect: ValueError names pressure and the record identity.
        Why: Silently dropping a variable changes the model's scientific task.
        """
        with self.assertRaises(ValueError) as caught:
            adapt_record(record_with(), forecast("state", "pressure"))
        self.assertIn("pressure", str(caught.exception))
        self.assertIn("record-a", str(caught.exception))

    def test_static_fields_are_not_repeated_over_time(self):
        """This test aims to verify that adapt_record rejects selected static fields.

        Test ID: TRJ13
        Given: A static x,y material field has no evolution axis.
        When: Request it as the forecast state.
        Expect: ValueError rejects the field.
        Why: Repeating a static coefficient as a dynamical variable would invent observations.
        """
        field = Field(
            np.ones((2, 3)),
            ("x", "y"),
            coordinates={"x": np.arange(2), "y": np.arange(3)},
        )
        with self.assertRaises(ValueError):
            adapt_record(record_with({"state": field}), forecast())

    def test_evolution_axis_must_be_named_time(self):
        """This test aims to verify that adapt_record requires the explicit time evolution axis.

        Test ID: TRJ14
        Given: A field evolves over an axis declared phase rather than time.
        When: Adapt it for forecasting.
        Expect: ValueError rejects the unsupported evolution declaration.
        Why: An arbitrary ordered coordinate must not silently become physical time.
        """
        field = Field(
            np.zeros((3, 2, 3)),
            ("phase", "x", "y"),
            evolution_axis="phase",
            coordinates={
                "phase": np.array([0.0, 1.0, 2.0]),
                "x": np.arange(2),
                "y": np.arange(3),
            },
        )
        with self.assertRaises(ValueError):
            adapt_record(record_with({"state": field}), forecast())

    def test_missing_spatial_axis_is_not_broadcast(self):
        """This test aims to verify that adapt_record rejects fields lacking a spatial axis.

        Test ID: TRJ15
        Given: A time-varying field declares only x or only y spatial variation.
        When: Adapt it to a two-dimensional trajectory.
        Expect: ValueError rejects both incomplete spatial declarations.
        Why: The adapter must not fabricate a missing dimension by broadcasting.
        """
        for axis in ("x", "y"):
            field = Field(
                np.zeros((3, 2)),
                ("time", axis),
                evolution_axis="time",
                coordinates={"time": np.array([0.0, 1.0, 2.0]), axis: np.arange(2)},
            )
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                adapt_record(record_with({"state": field}), forecast())

    def test_extra_axis_requires_a_channel_declaration(self):
        """This test aims to verify that adapt_record rejects unexplained dimensions.

        Test ID: TRJ16
        Given: A time,x,y field has an undeclared member axis of length two.
        When: Adapt the field.
        Expect: ValueError rejects the extra axis.
        Why: Ensemble members or tensor dimensions cannot be guessed to be output channels.
        """
        base = scalar_field()
        field = Field(
            np.stack((base.values, base.values), axis=-1),
            ("time", "x", "y", "member"),
            evolution_axis="time",
            coordinates=base.coordinates,
        )
        with self.assertRaises(ValueError):
            adapt_record(record_with({"state": field}), forecast())

    def test_channel_axis_cannot_also_be_spatial(self):
        """This test aims to verify that adapt_record keeps channel and spatial axes distinct.

        Test ID: TRJ17
        Given: A Datum field labels its x dimension as a two-component channel axis.
        When: Adapt the field as a spatial trajectory.
        Expect: ValueError rejects the conflicting interpretation.
        Why: One dimension cannot simultaneously represent spatial points and field components.
        """
        base = scalar_field()
        field = Field(
            base.values,
            base.axes,
            evolution_axis="time",
            channel_axis="x",
            channel_names=("a", "b"),
            coordinates=base.coordinates,
        )
        with self.assertRaises(ValueError):
            adapt_record(record_with({"state": field}), forecast())

    def test_all_physical_coordinate_vectors_are_required(self):
        """This test aims to verify that adapt_record requires time, x and y coordinates.

        Test ID: TRJ18
        Given: A well-shaped field omits one of its physical coordinate vectors.
        When: Adapt each incomplete declaration.
        Expect: ValueError rejects every missing coordinate.
        Why: Array positions alone do not define the physical domain or observation times.
        """
        base = scalar_field()
        for missing in ("time", "x", "y"):
            coordinates = dict(base.coordinates)
            del coordinates[missing]
            field = Field(
                base.values, base.axes, evolution_axis="time", coordinates=coordinates
            )
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                adapt_record(record_with({"state": field}), forecast())

    def test_selected_frame_count_must_be_available(self):
        """This test aims to verify that adapt_record refuses an insufficient stored trajectory.

        Test ID: TRJ19
        Given: Four stored frames and a task requesting five.
        When: Adapt the record.
        Expect: ValueError rejects the unmet frame count.
        Why: Truncation must not silently shorten the forecast task.
        """
        with self.assertRaises(ValueError):
            adapt_record(record_with(), forecast(frames=5))

    def test_selected_fields_require_equal_time_prefixes(self):
        """This test aims to verify that adapt_record rejects misaligned selected observation times.

        Test ID: TRJ20
        Given: Two fields have equal shapes but different time values in frame one.
        When: Select both fields.
        Expect: ValueError rejects their incompatible time prefixes.
        Why: Channel stacking must not combine observations from different physical times.
        """
        record = record_with(
            {
                "state": scalar_field(),
                "other": scalar_field(times=np.array([0.5, 1.0, 1.5, 2.5])),
            }
        )
        with self.assertRaises(ValueError):
            adapt_record(record, forecast("state", "other"))

    def test_unselected_time_suffixes_need_not_match(self):
        """This test aims to verify that adapt_record compares only the selected time prefix.

        Test ID: TRJ21
        Given: Two fields share three observations but have different later times and lengths.
        When: Select exactly the common three frames.
        Expect: Both fields pack successfully with the exact common physical times.
        Why: Observations outside the declared task must not impose unnecessary alignment rules.
        """
        record = record_with(
            {
                "state": scalar_field(),
                "other": scalar_field(times=np.array([0.5, 0.75, 1.5, 9.0, 11.0])),
            }
        )
        result = adapt_record(record, forecast("state", "other"))
        self.assertEqual(result.values.shape, (3, 2, 3, 2))
        np.testing.assert_array_equal(result.times, [0.5, 0.75, 1.5])

    def test_selected_fields_require_equal_spatial_coordinates(self):
        """This test aims to verify that adapt_record rejects incompatible spatial grids.

        Test ID: TRJ22
        Given: Two fields have a different x or y coordinate despite equal array shapes.
        When: Pack the fields as channels of one trajectory.
        Expect: ValueError rejects each spatial misalignment.
        Why: Matching array sizes do not prove that values describe the same physical points.
        """
        for changes in ({"x": np.array([-2, 4])}, {"y": np.array([8, 4, 0])}):
            record = record_with(
                {"state": scalar_field(), "other": scalar_field(**changes)}
            )
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                adapt_record(record, forecast("state", "other"))

    def test_selected_fields_require_equal_coordinate_units(self):
        """This test aims to verify that adapt_record rejects conflicting coordinate units.

        Test ID: TRJ23
        Given: Equal numerical grids with different known units or a known/unknown pair.
        When: Pack the fields together.
        Expect: ValueError rejects each incompatible unit declaration.
        Why: Equal numbers in seconds and milliseconds need not denote equal physical times.
        """
        for axis in ("time", "x", "y"):
            for other_unit in ("different", None):
                record = record_with(
                    {
                        "state": scalar_field(coordinate_units={axis: "known"}),
                        "other": scalar_field(coordinate_units={axis: other_unit}),
                    }
                )
                with (
                    self.subTest(axis=axis, unit=other_unit),
                    self.assertRaises(ValueError),
                ):
                    adapt_record(record, forecast("state", "other"))

    def test_float32_overflow_is_rejected(self):
        """This test aims to verify that adapt_record rejects values overflowing model precision.

        Test ID: TRJ24
        Given: A finite float64 scientific value larger than float32's finite range.
        When: Adapt the selected trajectory to float32.
        Expect: ValueError rejects the nonfinite converted value.
        Why: A valid source array must not silently become infinite model input.
        """
        field = scalar_field(offset=1e100)
        with self.assertRaises(ValueError):
            adapt_record(record_with({"state": field}), forecast())

    def test_unselected_fields_do_not_constrain_the_task(self):
        """This test aims to verify that adapt_record ignores unselected static and extreme fields.

        Test ID: TRJ25
        Given: State accompanies a static mask and an unselected float64 field above float32 range.
        When: Select state only.
        Expect: A one-channel trajectory containing state's original values is returned.
        Why: Source records may legitimately retain fields irrelevant to the forecast task.
        """
        record = record_with(
            {
                "state": scalar_field(),
                "mask": Field(np.ones((2, 3)), ("x", "y")),
                "extreme": scalar_field(offset=1e100),
            }
        )
        result = adapt_record(record, forecast())
        self.assertEqual(result.values.shape, (3, 2, 3, 1))
        np.testing.assert_array_equal(result.values[:, 0, 0, 0], [0, 100, 200])

    def test_unselected_frames_do_not_require_float32_range(self):
        """This test aims to verify that adapt_record converts only selected observations.

        Test ID: TRJ49
        Given: Three ordinary frames followed by a finite float64 frame above float32 range.
        When: Adapt a task selecting only the first three frames.
        Expect: Adaptation succeeds with the exact selected values in float32.
        Why: Conversion must not reject the task because of unselected observations.
        """
        original = scalar_field()
        values = original.values.copy()
        values[3] = 1e100
        field = Field(
            values,
            original.axes,
            evolution_axis="time",
            coordinates=original.coordinates,
        )
        result = adapt_record(record_with({"state": field}), forecast())
        np.testing.assert_array_equal(result.values[..., 0], original.values[:3])
        self.assertEqual(result.values.dtype, np.dtype("float32"))


class DatasetTests(unittest.TestCase):
    def test_construction_and_length_do_not_read_records(self):
        """This test aims to verify that TrajectoryDataset construction and length are lazy.

        Test ID: TRJ26
        Given: Two references and a reader deliberately failing if called.
        When: Construct the dataset and inspect its length.
        Expect: The length is two and the reader has no calls.
        Why: Dataset setup must not materialize trajectories before they are requested.
        """
        reader = Mock(side_effect=AssertionError("construction must not read"))
        dataset = TrajectoryDataset(
            [RecordRef("a", "a"), RecordRef("b", "b")], reader, forecast()
        )
        self.assertEqual(len(dataset), 2)
        reader.assert_not_called()

    def test_references_are_snapshotted_and_wrapper_is_frozen(self):
        """This test aims to verify that TrajectoryDataset owns its reference sequence.

        Test ID: TRJ27
        Given: A caller-owned reference list and a validated forecast task.
        When: Construct the dataset, mutate that list and try replacing its references.
        Expect: The stored tuple keeps the original identity and replacement is refused.
        Why: External mutation must not silently change the dataset's assigned membership.
        """
        original = RecordRef("a", "group")
        references = [original]
        dataset = TrajectoryDataset(references, Mock(), forecast())
        references.append(RecordRef("b", "other"))
        self.assertEqual(dataset.references, (original,))
        with self.assertRaises(FrozenInstanceError):
            dataset.references = ()

    def test_references_require_a_list_or_tuple(self):
        """This test aims to verify that TrajectoryDataset requires explicit ordered references.

        Test ID: TRJ28
        Given: A set, iterator, string or mapping instead of a list or tuple.
        When: Construct each dataset.
        Expect: TypeError rejects each container.
        Why: Membership order must be explicit and construction must not consume lazy iterators.
        """
        ref = RecordRef("a", "a")
        for references in ({ref}, iter([ref]), "a", {"a": ref}):
            with (
                self.subTest(kind=type(references).__name__),
                self.assertRaises(TypeError),
            ):
                TrajectoryDataset(references, Mock(), forecast())

    def test_empty_reference_collection_is_rejected(self):
        """This test aims to verify that TrajectoryDataset rejects an empty role.

        Test ID: TRJ29
        Given: No trajectory references.
        When: Construct a dataset.
        Expect: ValueError rejects the empty collection.
        Why: An experiment role needs observations and must not silently yield no batches.
        """
        with self.assertRaises(ValueError):
            TrajectoryDataset([], Mock(), forecast())

    def test_references_require_record_refs(self):
        """This test aims to verify that TrajectoryDataset validates every reference entry.

        Test ID: TRJ30
        Given: A valid reference followed by an ID string or Record object.
        When: Construct the dataset.
        Expect: TypeError rejects the unsupported entry without invoking the reader.
        Why: Group identity must remain available before any scientific data are loaded.
        """
        reader = Mock()
        for invalid in ("b", record_with()):
            with (
                self.subTest(kind=type(invalid).__name__),
                self.assertRaises(TypeError),
            ):
                TrajectoryDataset([RecordRef("a", "a"), invalid], reader, forecast())
        reader.assert_not_called()

    def test_duplicate_record_ids_are_rejected(self):
        """This test aims to verify that TrajectoryDataset rejects repeated record identities.

        Test ID: TRJ31
        Given: The same record ID appears twice with equal or different group IDs.
        When: Construct the dataset.
        Expect: ValueError rejects both duplicate-ID collections.
        Why: Multiplicity must not silently overweight one scientific record.
        """
        for second_group in ("group", "other"):
            with self.subTest(group=second_group), self.assertRaises(ValueError):
                TrajectoryDataset(
                    [RecordRef("a", "group"), RecordRef("a", second_group)],
                    Mock(),
                    forecast(),
                )

    def test_distinct_records_may_share_a_group(self):
        """This test aims to verify that TrajectoryDataset permits related records within one role.

        Test ID: TRJ32
        Given: Two distinct record IDs share their declared scientific group.
        When: Construct the dataset.
        Expect: Both references remain present in their supplied order.
        Why: Group separation applies across roles, not to relatives inside one role.
        """
        references = [RecordRef("b", "same"), RecordRef("a", "same")]
        dataset = TrajectoryDataset(references, Mock(), forecast())
        self.assertEqual(dataset.references, tuple(references))

    def test_reader_must_be_callable(self):
        """This test aims to verify that TrajectoryDataset requires a callable record reader.

        Test ID: TRJ33
        Given: None or a record catalog mapping in the reader position.
        When: Construct each dataset.
        Expect: TypeError rejects the reader.
        Why: On-demand reads require an explicit callable contract rather than inferred lookup.
        """
        for reader in (None, {"a": record_with()}):
            with self.subTest(kind=type(reader).__name__), self.assertRaises(TypeError):
                TrajectoryDataset([RecordRef("a", "a")], reader, forecast())

    def test_dataset_task_must_be_a_forecast_config(self):
        """This test aims to verify that TrajectoryDataset validates its forecast declaration.

        Test ID: TRJ34
        Given: A valid reader and references but a mapping or None as task.
        When: Construct each dataset.
        Expect: TypeError rejects the task without a record read.
        Why: Invalid task configuration should fail before lazy access begins.
        """
        reader = Mock()
        for task in (None, {"fields": ["state"], "history": 1, "frames": 3}):
            with self.subTest(task=task), self.assertRaises(TypeError):
                TrajectoryDataset([RecordRef("a", "a")], reader, task)
        reader.assert_not_called()

    def test_indices_require_python_integers(self):
        """This test aims to verify that TrajectoryDataset rejects unsupported index types.

        Test ID: TRJ35
        Given: Boolean, NumPy integer, floating-point, string and slice indices.
        When: Index a one-record dataset with each value.
        Expect: TypeError occurs before invoking the reader.
        Why: Index coercion and implicit slicing could hide unintended reads or membership changes.
        """
        reader = Mock()
        dataset = TrajectoryDataset([RecordRef("a", "a")], reader, forecast())
        for index in (True, np.int64(0), 0.0, "0", slice(None)):
            with self.subTest(index=index), self.assertRaises(TypeError):
                dataset[index]
        reader.assert_not_called()

    def test_bounds_are_checked_before_reading(self):
        """This test aims to verify that TrajectoryDataset checks bounds before record I/O.

        Test ID: TRJ36
        Given: A two-record dataset and indices two, minus three and a large positive integer.
        When: Request each out-of-range index.
        Expect: IndexError occurs with no reader calls.
        Why: Invalid positions must not trigger expensive reads or wrap into valid membership.
        """
        reader = Mock()
        dataset = TrajectoryDataset(
            [RecordRef("a", "a"), RecordRef("b", "b")], reader, forecast()
        )
        for index in (2, -3, 1000):
            with self.subTest(index=index), self.assertRaises(IndexError):
                dataset[index]
        reader.assert_not_called()

    def test_negative_index_reads_the_corresponding_identity(self):
        """This test aims to verify that TrajectoryDataset supports ordinary negative indexing.

        Test ID: TRJ37
        Given: Two records ordered b then a.
        When: Request index minus one and minus two.
        Expect: The reader receives a then b exactly once per access.
        Why: Negative indexing must follow declared membership order without sorting identities.
        """
        a = record_with(record_id="a", group_id="a")
        b = record_with(record_id="b", group_id="b")
        reader = Mock(side_effect={"a": a, "b": b}.__getitem__)
        dataset = TrajectoryDataset([b.ref, a.ref], reader, forecast())
        self.assertEqual(dataset[-1].ref, a.ref)
        self.assertEqual(dataset[-2].ref, b.ref)
        self.assertEqual(reader.call_args_list, [(("a",),), (("b",),)])

    def test_each_access_performs_one_fresh_record_read(self):
        """This test aims to verify that TrajectoryDataset does not cache loaded trajectories.

        Test ID: TRJ38
        Given: A reader returns the same identity first with zero then with 1000 at frame zero.
        When: Request that position twice.
        Expect: Two reader calls occur and each result reflects the corresponding read.
        Why: The dataset must keep memory bounded to requested results and expose source read behavior.
        """
        first = record_with()
        second = record_with({"state": scalar_field(offset=1000)})
        reader = Mock(side_effect=[first, second])
        dataset = TrajectoryDataset([first.ref], reader, forecast())
        self.assertEqual(dataset[0].values[0, 0, 0, 0], 0)
        self.assertEqual(dataset[0].values[0, 0, 0, 0], 1000)
        self.assertEqual(reader.call_args_list, [(("record-a",),), (("record-a",),)])

    def test_reader_must_return_a_record(self):
        """This test aims to verify that TrajectoryDataset validates the reader's return type.

        Test ID: TRJ39
        Given: A reader returns None or a field instead of a Record.
        When: Request its dataset position.
        Expect: TypeError rejects the result after exactly one read.
        Why: Adaptation must not accept unvalidated source results by structural coincidence.
        """
        for value in (None, scalar_field()):
            reader = Mock(return_value=value)
            dataset = TrajectoryDataset([RecordRef("a", "a")], reader, forecast())
            with self.subTest(kind=type(value).__name__), self.assertRaises(TypeError):
                dataset[0]
            reader.assert_called_once_with("a")

    def test_reader_identity_must_match_record_and_group(self):
        """This test aims to verify that TrajectoryDataset verifies the complete requested identity.

        Test ID: TRJ40
        Given: A reader returns the wrong record ID or the wrong group ID.
        When: Request record-a/group-a.
        Expect: ValueError rejects each mismatched reference before adaptation.
        Why: Reading a different scientific identity invalidates the assigned split membership.
        """
        for identity in (("other", "group-a"), ("record-a", "other")):
            reader = Mock(
                return_value=record_with(record_id=identity[0], group_id=identity[1])
            )
            dataset = TrajectoryDataset(
                [RecordRef("record-a", "group-a")], reader, forecast()
            )
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                dataset[0]
            reader.assert_called_once_with("record-a")

    def test_iteration_propagates_reader_index_errors(self):
        """This test aims to verify that TrajectoryDataset iteration preserves source IndexErrors.

        Test ID: TRJ41
        Given: The second record reader call raises an IndexError representing malformed source data.
        When: Consume the dataset iterator after its first valid trajectory.
        Expect: The identical source exception propagates rather than terminating iteration silently.
        Why: Python's implicit sequence iteration would otherwise hide an incomplete experiment role.
        """
        first = record_with()
        failure = IndexError("source trajectory is missing")
        reader = Mock(side_effect=[first, failure])
        dataset = TrajectoryDataset(
            [first.ref, RecordRef("other", "other")], reader, forecast()
        )
        iterator = iter(dataset)
        self.assertEqual(next(iterator).ref, first.ref)
        with self.assertRaises(IndexError) as caught:
            next(iterator)
        self.assertIs(caught.exception, failure)

    def test_different_trajectories_may_have_different_times_and_grids(self):
        """This test aims to verify that TrajectoryDataset imposes no cross-record grid equality.

        Test ID: TRJ42
        Given: One record has a two-by-three grid and another a three-by-two grid at different times.
        When: Read both trajectories from the same dataset.
        Expect: Each keeps its own shape and physical times.
        Why: Reader-level variation is valid; any batching compatibility rule belongs to a later layer.
        """
        first = record_with()
        second = record_with(
            {
                "state": scalar_field(
                    times=np.array([4.0, 5.0, 9.0]),
                    x=np.array([1, 2, 3]),
                    y=np.array([7, 8]),
                )
            },
            record_id="other",
            group_id="other",
        )
        reader = Mock(side_effect=[first, second])
        dataset = TrajectoryDataset([first.ref, second.ref], reader, forecast())
        left, right = list(dataset)
        self.assertEqual(left.values.shape, (3, 2, 3, 1))
        self.assertEqual(right.values.shape, (3, 3, 2, 1))
        np.testing.assert_array_equal(left.times, [0.5, 0.75, 1.5])
        np.testing.assert_array_equal(right.times, [4, 5, 9])


class GeneratedIntegrationTests(unittest.TestCase):
    def check_prepared_roles(self, split):
        """Use real generated preparation and replay, then adapt its authoritative roles."""
        source = GeneratedSourceConfig(
            source_id="tiny-diffusion",
            provider="datum",
            problem="controlled_diffusion",
            n_records=6,
            generation_seed=31,
            parameters={"N": 8, "T": 4, "dt": 0.1, "ic_max_mode": 2},
        )
        with tempfile.TemporaryDirectory(
            prefix="operatorbench-trajectories-generated-"
        ) as root:
            path = Path(root) / "prepared"
            prepare_generated(source, path, split=split, workers=1)
            records, plan = load_prepared(path)
        catalog = {record.record_id: record for record in records}
        for membership in plan.folds:
            for role in ("train", "val", "test"):
                references = getattr(membership, role)
                reader = Mock(side_effect=catalog.__getitem__)
                dataset = TrajectoryDataset(references, reader, forecast(history=2))
                reader.assert_not_called()
                observed = list(dataset)
                self.assertEqual(tuple(item.ref for item in observed), references)
                for result in observed:
                    original = catalog[result.ref.record_id]
                    field = original.fields["state"]
                    self.assertEqual(result.values.shape, (3, 8, 8, 1))
                    for t in range(3):
                        np.testing.assert_array_equal(
                            result.values[t, :, :, 0], field.values[t, 0]
                        )
                    np.testing.assert_allclose(
                        result.times, [0, 0.1, 0.2], rtol=0, atol=1e-15
                    )
                    self.assertEqual(result.source_id, source.source_id)
                    self.assertIs(result.provenance, original.provenance)
                self.assertEqual(reader.call_count, len(references))

    def test_generated_kfold_preparation_and_replay_remain_usable(self):
        """This test aims to verify that TrajectoryDataset adapts prepared generated k-fold roles.

        Test ID: TRJ43
        Given: Six real diffusion trajectories persisted with three cyclic group folds.
        When: Replay the preparation and lazily adapt every saved role through its record catalog.
        Expect: Identities, scientific values, times and source provenance match the saved records.
        Why: The shared adapter must preserve generated experiments alongside external sources.
        """
        self.check_prepared_roles(GroupKFoldConfig(n_splits=3, seed=43))

    def test_generated_holdout_preparation_and_replay_remain_usable(self):
        """This test aims to verify that TrajectoryDataset adapts prepared generated holdout roles.

        Test ID: TRJ44
        Given: Six real diffusion trajectories persisted with two fixed-test repeated holdouts.
        When: Replay the preparation and adapt every saved role through the eager record catalog.
        Expect: Each dataset retains its saved membership and the generated time/channel values.
        Why: Supporting The Well must not remove the existing repeated-holdout experiment path.
        """
        self.check_prepared_roles(
            RepeatedHoldoutConfig(
                n_repeats=2,
                n_val_groups=1,
                n_test_groups=2,
                test_policy="fixed",
                seed=43,
            )
        )


def write_well_fixture(path, *, dataset_name, offset):
    """Write two sample-distinct trajectories in reversed native spatial axis order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    density = np.empty((2, 4, 3, 2), dtype=np.float64)
    for sample in range(2):
        for time in range(4):
            for y in range(3):
                for x in range(2):
                    density[sample, time, y, x] = (
                        offset + 1000 * sample + 100 * time + 10 * x + y
                    )
    with h5py.File(path, "w") as file:
        file.attrs["dataset_name"] = dataset_name
        file.attrs["n_spatial_dims"] = 2
        file.attrs["n_trajectories"] = 2
        file.attrs["grid_type"] = "cartesian"
        dimensions = file.create_group("dimensions")
        dimensions.attrs["spatial_dims"] = ["y", "x"]
        for name, values, varying in (
            (
                "time",
                np.array([[0, 0.5, 2, 5], [10, 11, 14, 19]], dtype=np.float64),
                True,
            ),
            ("x", np.array([-3, 2]), False),
            ("y", np.array([7, 4, -2], dtype=np.float32), False),
        ):
            coordinate = dimensions.create_dataset(name, data=values)
            coordinate.attrs["sample_varying"] = varying
        for group_name, fields in (
            ("t0_fields", {"density": density}),
            (
                "t1_fields",
                {"velocity": np.stack((density + 20, density + 40), axis=-1)},
            ),
            ("t2_fields", {}),
            ("scalars", {}),
        ):
            group = file.create_group(group_name)
            group.attrs["field_names"] = np.array(
                list(fields), dtype=h5py.string_dtype()
            )
            for name, values in fields.items():
                field = group.create_dataset(name, data=values)
                field.attrs["sample_varying"] = True
                field.attrs["time_varying"] = True
                field.attrs["dim_varying"] = [True, True]
        file.create_group("boundary_conditions")


@unittest.skipIf(
    h5py is None, "Optional h5py is needed for local HDF5 integration fixtures"
)
class WellIntegrationTests(unittest.TestCase):
    def collection(self, root, dataset_name="turbulent_radiative_layer_2D"):
        for split, offset in (("train", 0), ("valid", 10000), ("test", 20000)):
            write_well_fixture(
                root / "data" / split / "tiny.h5",
                dataset_name=dataset_name,
                offset=offset,
            )
        return index_well(
            WellSourceConfig(
                source_id="local-well",
                dataset_id="fixture-release",
                dataset_name=dataset_name,
                data_path=root,
                revision="fixture-revision",
            )
        )

    def test_official_roles_keep_native_membership_and_numeric_values(self):
        """This test aims to verify that TrajectoryDataset consumes official Well role references.

        Test ID: TRJ45
        Given: Local train, valid and test HDF5 fixtures with distinct samples and reversed y,x storage.
        When: Read each official role using collection.read and select velocity then density.
        Expect: Exact independent channel values, role identities and native valid provenance survive.
        Why: The integration must map scientific axes while preserving The Well's prescribed assignment.
        """
        with tempfile.TemporaryDirectory(
            prefix="operatorbench-trajectories-well-"
        ) as directory:
            collection = self.collection(Path(directory))
            for role, native, offset in (
                ("train", "train", 0),
                ("val", "valid", 10000),
                ("test", "test", 20000),
            ):
                references = getattr(collection.membership, role)
                dataset = TrajectoryDataset(
                    references, collection.read, forecast("velocity", "density")
                )
                result = dataset[1]
                self.assertEqual(result.ref, references[1])
                self.assertEqual(result.provenance["official_split"], native)
                self.assertEqual(result.provenance["file"], f"data/{native}/tiny.h5")
                self.assertEqual(result.provenance["trajectory_index"], 1)
                self.assertEqual(result.source_id, "local-well")
                self.assertEqual(
                    result.channels,
                    (
                        Channel("velocity", "y", None),
                        Channel("velocity", "x", None),
                        Channel("density", None, None),
                    ),
                )
                np.testing.assert_array_equal(result.times, [10, 11, 14])
                expected = np.empty((3, 2, 3, 3), dtype=np.float32)
                for t in range(3):
                    for x in range(2):
                        for y in range(3):
                            value = offset + 1000 + 100 * t + 10 * x + y
                            expected[t, x, y] = [value + 20, value + 40, value]
                np.testing.assert_array_equal(result.values, expected)

    def test_well_access_reads_only_requested_sample_and_closes_file(self):
        """This test aims to verify that TrajectoryDataset defers Well reads to one requested sample.

        Test ID: TRJ46
        Given: Indexed local Well fixtures and an unrelated sample corrupted with NaN afterward.
        When: Construct a train dataset and read only its second trajectory twice.
        Expect: Construction reads nothing, both reads succeed, and no HDF5 handle remains open.
        Why: The dataset must neither preload other samples nor cache data or retain file handles.
        """
        with tempfile.TemporaryDirectory(
            prefix="operatorbench-trajectories-well-"
        ) as directory:
            root = Path(directory)
            collection = self.collection(root)
            path = root / "data" / "train" / "tiny.h5"
            with h5py.File(path, "r+") as file:
                file["t0_fields/density"][0, 0, 0, 0] = np.nan
            reader = Mock(wraps=collection.read)
            baseline = h5py.h5f.get_obj_count()
            dataset = TrajectoryDataset(
                collection.membership.train, reader, forecast("density")
            )
            reader.assert_not_called()
            first = dataset[1]
            self.assertEqual(h5py.h5f.get_obj_count(), baseline)
            with h5py.File(path, "r+") as file:
                file["t0_fields/density"][1, 0, 0, 0] = 4321
            second = dataset[1]
            self.assertEqual(first.values[0, 0, 0, 0], 1000)
            self.assertEqual(second.values[0, 0, 0, 0], 4321)
            self.assertEqual(reader.call_count, 2)
            self.assertEqual(h5py.h5f.get_obj_count(), baseline)

    def test_helmholtz_selector_uses_the_same_adapter(self):
        """This test aims to verify that TrajectoryDataset accepts the supported Helmholtz source.

        Test ID: TRJ47
        Given: A tiny valid Well file declares helmholtz_staircase and sample-specific times.
        When: Read a test-role trajectory through the shared adapter.
        Expect: The dataset name, native test provenance and physical sample times are retained.
        Why: The adapter must depend on scientific records rather than hard-coded turbulent-source names.
        """
        with tempfile.TemporaryDirectory(
            prefix="operatorbench-trajectories-helmholtz-"
        ) as directory:
            collection = self.collection(
                Path(directory), dataset_name="helmholtz_staircase"
            )
            dataset = TrajectoryDataset(
                collection.membership.test, collection.read, forecast("density")
            )
            result = dataset[1]
            self.assertEqual(result.provenance["dataset_name"], "helmholtz_staircase")
            self.assertEqual(result.provenance["official_split"], "test")
            np.testing.assert_array_equal(result.times, [10, 11, 14])


class ImportTests(unittest.TestCase):
    def test_module_import_needs_no_training_or_hdf5_backend(self):
        """This test aims to verify that importing trajectories requires no training or HDF5 backend.

        Test ID: TRJ48
        Given: A fresh interpreter with import hooks rejecting torch, neuralop, lightning and h5py.
        When: Import the trajectories module.
        Expect: Import succeeds without touching any deliberately blocked dependency.
        Why: Scientific adaptation and injected readers must remain usable independently of model stacks.
        """
        code = dedent("""
            import importlib.abc
            import sys
            class Block(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in {'torch', 'neuralop', 'lightning', 'h5py', 'the_well'}:
                        raise RuntimeError('unexpected optional dependency: ' + fullname)
            sys.meta_path.insert(0, Block())
            import operatorbench.data.trajectories
        """)
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
