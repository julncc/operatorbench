"""Check one-pass training-only scales against analytic and native-file evidence."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import h5py
import numpy as np
import torch

from datum.config import WellSourceConfig
from datum.records import Field, Record
from datum.sources.well import index_well
from datum.splits import FoldMembership, RecordRef
from operatorbench.data.batches import TrajectoryLayout
from operatorbench.data.data_config import ForecastConfig
from operatorbench.data.normalization import (
    denormalize,
    fit_max_abs,
    fit_trajectory_max_abs,
    normalize,
)
from operatorbench.data.trajectories import Channel, TrajectoryDataset, adapt_record

TRAIN = (RecordRef("train-a", "group-a"), RecordRef("train-b", "group-b"))
VAL = (RecordRef("validation", "group-val"),)
TEST = (RecordRef("test", "group-test"),)
MEMBERSHIP = FoldMembership(index=0, train=TRAIN, val=VAL, test=TEST)
TASK = ForecastConfig(fields=("state",), history=1, frames=3)
LAYOUT = TrajectoryLayout(
    shape=(3, 1, 2, 2),
    channels=(Channel("state", "u", "Pa"), Channel("state", "v", "Pa")),
    coordinate_units=("s", "m", "m"),
)


def record(
    reference,
    frames,
    *,
    components=("u", "v"),
    unit="Pa",
    coordinate_units=None,
    times=None,
    nx=1,
    x_offset=0,
    extra_field=False,
):
    """Make two-channel fields whose values are constant over each spatial frame."""
    frames = np.asarray(frames, dtype=np.float64)
    values = np.broadcast_to(frames[:, None, None, :], (len(frames), nx, 2, 2))
    coordinates = {
        "time": (
            np.arange(len(frames), dtype=np.float64)
            if times is None
            else np.asarray(times, dtype=np.float64)
        ),
        "x": np.arange(nx, dtype=np.float64) + x_offset,
        "y": np.asarray([0.0, 2.0]),
    }
    units = (
        {"time": "s", "x": "m", "y": "m"}
        if coordinate_units is None
        else coordinate_units
    )
    fields = {
        "state": Field(
            values,
            ("time", "x", "y", "component"),
            evolution_axis="time",
            channel_axis="component",
            channel_names=components,
            unit=unit,
            coordinates=coordinates,
            coordinate_units=units,
        )
    }
    if extra_field:
        fields["unselected"] = Field(
            np.full((len(frames), nx, 2), 1e6),
            ("time", "x", "y"),
            evolution_axis="time",
            coordinates=coordinates,
            coordinate_units=units,
        )
    return Record(
        record_id=reference.record_id,
        group_id=reference.group_id,
        source_id="normalization-fixture",
        fields=fields,
    )


class CountingReader:
    """Expose source reads and deliberately injected failures without caching adapters."""

    def __init__(self, records):
        self.records = {item.record_id: item for item in records}
        self.calls = []
        self.before_read = None
        self.errors = {}

    def __call__(self, record_id):
        if self.before_read is not None:
            self.before_read()
        self.calls.append(record_id)
        if record_id in self.errors:
            raise self.errors[record_id]
        return self.records[record_id]


def fixture(records=None):
    if records is None:
        records = (
            record(TRAIN[0], [[-2, 4], [3, -8], [1, 6]]),
            record(TRAIN[1], [[-9, 1], [4, -7], [2, 5]]),
            record(VAL[0], [[90, -80], [18, -16], [27, 24]]),
            record(TEST[0], [[-180, 160], [36, 32], [45, -40]]),
        )
    reader = CountingReader(records)
    return TrajectoryDataset(TRAIN, reader, TASK), reader


def fit(training, **changes):
    options = {"membership": MEMBERSHIP, "layout": LAYOUT}
    options.update(changes)
    return fit_trajectory_max_abs(training, **options)


def write_native(path, values):
    """Write a small Well scalar field with explicitly supplied sample/frame values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype=np.float32)
    with h5py.File(path, "w") as handle:
        handle.attrs["dataset_name"] = "helmholtz_staircase"
        handle.attrs["n_spatial_dims"] = 2
        handle.attrs["n_trajectories"] = values.shape[0]
        handle.attrs["grid_type"] = "cartesian"
        dimensions = handle.create_group("dimensions")
        dimensions.attrs["spatial_dims"] = ["x", "y"]
        for name, coordinates in (
            ("time", [0.0, 0.25, 1.0]),
            ("x", [0.0]),
            ("y", [-1.0, 1.0]),
        ):
            dimension = dimensions.create_dataset(name, data=coordinates)
            dimension.attrs["sample_varying"] = False
        for name in ("t0_fields", "t1_fields", "t2_fields", "scalars"):
            group = handle.create_group(name)
            group.attrs["field_names"] = np.array(
                ["state"] if name == "t0_fields" else [], dtype=h5py.string_dtype()
            )
            if name == "t0_fields":
                expanded = np.broadcast_to(
                    values[:, :, None, None], (*values.shape, 1, 2)
                )
                field = group.create_dataset("state", data=expanded)
                field.attrs["sample_varying"] = True
                field.attrs["time_varying"] = True
                field.attrs["dim_varying"] = [True, True]
        handle.create_group("boundary_conditions")


class TrajectoryNormalizationTests(unittest.TestCase):
    def test_channel_extrema_include_history_and_targets_across_records(self):
        """This test aims to verify that fit_trajectory_max_abs reduces all selected observations.

        Test ID: LN01
        Given: Channel u reaches minus nine in the second history and v reaches minus eight in the first target.
        When: Fit the two training records.
        Expect: The ordered float32 CPU scales are nine and eight.
        Why: Both initial histories and forecast targets contribute to per-channel training statistics.
        """
        training, _ = fixture()
        actual = fit(training)
        torch.testing.assert_close(actual, torch.tensor([9.0, 8.0]))
        self.assertEqual(actual.device.type, "cpu")
        self.assertEqual(actual.dtype, torch.float32)

    def test_training_is_read_once_in_declared_order(self):
        """This test aims to verify that fit_trajectory_max_abs performs exactly one training pass.

        Test ID: LN02
        Given: Two training records and held-out readers configured to fail if accessed.
        When: Fit the training dataset.
        Expect: Only train-a and then train-b are read, once each.
        Why: Repeated disk reads waste preparation time and held-out reads risk information leakage.
        """
        training, reader = fixture()
        reader.errors = {
            ref.record_id: AssertionError("held-out read") for ref in VAL + TEST
        }
        fit(training)
        self.assertEqual(reader.calls, ["train-a", "train-b"])

    def test_adapted_arrays_are_released_before_the_next_read(self):
        """This test aims to verify that fit_trajectory_max_abs retains no completed trajectory arrays.

        Test ID: LN03
        Given: Weak references to every actual adapted values array and a callback before each source read.
        When: Fit both training records and inspect the weak references between reads and afterward.
        Expect: Every previously reduced array is already released before the next read.
        Why: Streaming statistics must not accumulate trajectories or overlap consecutive adapted arrays.
        """
        training, reader = fixture()
        arrays = []

        def capture(item, task):
            trajectory = adapt_record(item, task)
            arrays.append(weakref.ref(trajectory.values))
            return trajectory

        def check_released():
            self.assertTrue(all(reference() is None for reference in arrays))

        reader.before_read = check_released
        with patch("operatorbench.data.trajectories.adapt_record", side_effect=capture):
            fit(training)
        self.assertEqual(len(arrays), 2)
        check_released()

    def test_channel_may_be_zero_in_individual_records(self):
        """This test aims to verify that fit_trajectory_max_abs allows locally zero channels.

        Test ID: LN04
        Given: The first record has only u equal to two and the second only v equal to minus five.
        When: Fit both records.
        Expect: The scales are two and five without an early zero-channel failure.
        Why: A channel needs nonzero support somewhere in training, not in every trajectory.
        """
        training, _ = fixture(
            (record(TRAIN[0], [[2, 0]] * 3), record(TRAIN[1], [[0, -5]] * 3))
        )
        torch.testing.assert_close(fit(training), torch.tensor([2.0, 5.0]))

    def test_globally_zero_channel_is_rejected_after_full_pass(self):
        """This test aims to verify that fit_trajectory_max_abs rejects an unusable global divisor.

        Test ID: LN05
        Given: Channel v remains zero in both training records while u is nonzero.
        When: Fit the complete training dataset.
        Expect: Both records are read before a nonzero-scale ValueError is raised.
        Why: Zero-channel validation must use the complete role rather than a partial prefix.
        """
        training, reader = fixture(
            (record(TRAIN[0], [[2, 0]] * 3), record(TRAIN[1], [[3, 0]] * 3))
        )
        with self.assertRaisesRegex(ValueError, "nonzero"):
            fit(training)
        self.assertEqual(reader.calls, ["train-a", "train-b"])

    def test_only_requested_fields_and_frame_prefix_contribute(self):
        """This test aims to verify that fit_trajectory_max_abs follows the forecast selection.

        Test ID: LN06
        Given: Selected state frames peak at three and eight, a fourth frame at thousands, and an unselected field at a million.
        When: Fit a task requesting state and the first three frames only.
        Expect: The scales remain three and eight in requested component order.
        Why: Values outside the experiment's field and frame selection must not change its normalization.
        """
        frames = [[-2, 4], [3, -8], [1, 6], [1000, -2000]]
        training, _ = fixture(
            tuple(record(ref, frames, extra_field=True) for ref in TRAIN)
        )
        torch.testing.assert_close(fit(training), torch.tensor([3.0, 8.0]))

    def test_streaming_scale_equals_eager_scale(self):
        """This test aims to verify that lazy and eager normalization share the same numerical rule.

        Test ID: LN07
        Given: The same two-channel training records adapted eagerly and through an on-demand dataset.
        When: Fit both representations.
        Expect: Their scale tensors are exactly equal.
        Why: Generated-data and external-data experiments must use comparable maximum-absolute scaling.
        """
        training, reader = fixture()
        eager = torch.from_numpy(
            np.stack(
                [
                    adapt_record(reader.records[ref.record_id], TASK).values
                    for ref in TRAIN
                ]
            )
        )
        torch.testing.assert_close(fit(training), fit_max_abs(eager), rtol=0, atol=0)

    def test_heldout_values_use_the_fixed_training_scale(self):
        """This test aims to verify that normalize reuses lazy training scales for held-out data.

        Test ID: LN08
        Given: Training scales nine and eight, validation values ten times larger, and test values twenty times larger.
        When: Normalize and denormalize each held-out tensor with the fitted scales.
        Expect: Held-out magnitudes can exceed one, physical values are restored, and fitting performs no further reads.
        Why: Evaluation must preserve training-only statistics without clipping or refitting on held-out values.
        """
        training, reader = fixture()
        scale = fit(training)
        for reference, expected in ((VAL[0], [10.0, -10.0]), (TEST[0], [-20.0, 20.0])):
            with self.subTest(role=reference.record_id):
                values = torch.from_numpy(
                    adapt_record(reader.records[reference.record_id], TASK).values
                ).unsqueeze(0)
                scaled = normalize(values, scale)
                torch.testing.assert_close(scaled[0, 0, 0, 0], torch.tensor(expected))
                torch.testing.assert_close(denormalize(scaled, scale), values)
        self.assertEqual(reader.calls, ["train-a", "train-b"])

    def test_heldout_membership_is_rejected_before_io(self):
        """This test aims to verify that fit_trajectory_max_abs refuses held-out references before reading data.

        Test ID: LN09
        Given: Datasets containing validation, test, or training plus a held-out record.
        When: Fit them against the authoritative training membership.
        Expect: Every attempt raises ValueError and the reader receives no calls.
        Why: A caller must not fit held-out observations merely by passing them under a training argument.
        """
        _, reader = fixture()
        for references in (VAL, TEST, TRAIN + VAL, TRAIN + TEST):
            with (
                self.subTest(references=references),
                self.assertRaisesRegex(ValueError, "membership.train"),
            ):
                fit(TrajectoryDataset(references, reader, TASK))
        self.assertEqual(reader.calls, [])

    def test_training_reference_order_is_authoritative(self):
        """This test aims to verify that fit_trajectory_max_abs requires saved training reference order.

        Test ID: LN10
        Given: Both training records in reversed order.
        When: Fit against the original ordered membership.
        Expect: A membership ValueError occurs before any reader call.
        Why: Fitting must replay the declared source sequence instead of silently accepting a different assignment.
        """
        _, reader = fixture()
        with self.assertRaisesRegex(ValueError, "membership.train"):
            fit(TrajectoryDataset(tuple(reversed(TRAIN)), reader, TASK))
        self.assertEqual(reader.calls, [])

    def test_training_group_identity_must_match_membership(self):
        """This test aims to verify that fit_trajectory_max_abs compares complete training identities.

        Test ID: LN11
        Given: The expected record IDs with a changed group identity for train-a.
        When: Fit against the authoritative membership.
        Expect: A membership ValueError occurs without reading a source record.
        Why: Record names alone cannot establish that the supplied scientific grouping is unchanged.
        """
        _, reader = fixture()
        changed = (RecordRef("train-a", "different-group"), TRAIN[1])
        with self.assertRaisesRegex(ValueError, "membership.train"):
            fit(TrajectoryDataset(changed, reader, TASK))
        self.assertEqual(reader.calls, [])

    def test_omitted_training_records_are_rejected_before_io(self):
        """This test aims to verify that fit_trajectory_max_abs requires complete training membership.

        Test ID: LN12
        Given: Only the first of two assigned training records.
        When: Fit against the full authoritative membership.
        Expect: A membership ValueError occurs before data is read.
        Why: Fitting a silent subset can underestimate scales and misrepresent preparation provenance.
        """
        _, reader = fixture()
        with self.assertRaisesRegex(ValueError, "membership.train"):
            fit(TrajectoryDataset(TRAIN[:1], reader, TASK))
        self.assertEqual(reader.calls, [])

    def test_training_requires_a_trajectory_dataset(self):
        """This test aims to verify that fit_trajectory_max_abs rejects undeclared array collections.

        Test ID: LN13
        Given: A plain list instead of a dataset carrying training references.
        When: Request membership-bound fitting.
        Expect: TypeError identifies the required TrajectoryDataset.
        Why: Array collections cannot establish the identity contract needed by the lazy fitting API.
        """
        with self.assertRaisesRegex(TypeError, "TrajectoryDataset"):
            fit([])

    def test_membership_requires_a_validated_fold(self):
        """This test aims to verify that fit_trajectory_max_abs requires validated role membership.

        Test ID: LN14
        Given: A real training dataset and a dictionary in place of FoldMembership.
        When: Fit channel scales.
        Expect: TypeError identifies FoldMembership before any read occurs.
        Why: Training isolation relies on the split object's disjoint and nonempty role validation.
        """
        training, reader = fixture()
        with self.assertRaisesRegex(TypeError, "FoldMembership"):
            fit(training, membership={"train": TRAIN})
        self.assertEqual(reader.calls, [])

    def test_layout_requires_an_explicit_trajectory_layout(self):
        """This test aims to verify that fit_trajectory_max_abs requires declared channel semantics.

        Test ID: LN15
        Given: A training dataset with no explicit TrajectoryLayout.
        When: Fit using layout None.
        Expect: TypeError identifies TrajectoryLayout before any read occurs.
        Why: Channel scales must be tied to an explicit schema rather than an implicitly sampled record.
        """
        training, reader = fixture()
        with self.assertRaisesRegex(TypeError, "TrajectoryLayout"):
            fit(training, layout=None)
        self.assertEqual(reader.calls, [])

    def test_later_record_shape_must_match_layout(self):
        """This test aims to verify that fit_trajectory_max_abs checks every record's tensor shape.

        Test ID: LN16
        Given: A correctly shaped first record and a second record with two x coordinates instead of one.
        When: Fit both training records.
        Expect: ValueError names train-b and the layout mismatch.
        Why: A reference record alone cannot establish that all reduced observations share a batch schema.
        """
        training, _ = fixture(
            (record(TRAIN[0], [[1, 2]] * 3), record(TRAIN[1], [[1, 2]] * 3, nx=2))
        )
        with self.assertRaisesRegex(ValueError, "train-b.*layout"):
            fit(training)

    def test_later_component_order_must_match_layout(self):
        """This test aims to verify that fit_trajectory_max_abs rejects reordered channel meaning.

        Test ID: LN17
        Given: Equal tensor shapes but the second record declares components v then u.
        When: Fit scales declared for u then v.
        Expect: ValueError names train-b and the layout mismatch.
        Why: Positionally combining different physical components would silently corrupt their scales.
        """
        training, _ = fixture(
            (
                record(TRAIN[0], [[1, 2]] * 3),
                record(TRAIN[1], [[1, 2]] * 3, components=("v", "u")),
            )
        )
        with self.assertRaisesRegex(ValueError, "train-b.*layout"):
            fit(training)

    def test_later_field_units_must_match_layout(self):
        """This test aims to verify that fit_trajectory_max_abs rejects incompatible value units.

        Test ID: LN18
        Given: Matching component names but train-b declares kPa instead of Pa.
        When: Fit against the Pa layout.
        Expect: ValueError names train-b and the layout mismatch.
        Why: Numerical extrema cannot be combined across declared physical units without an explicit conversion.
        """
        training, _ = fixture(
            (record(TRAIN[0], [[1, 2]] * 3), record(TRAIN[1], [[1, 2]] * 3, unit="kPa"))
        )
        with self.assertRaisesRegex(ValueError, "train-b.*layout"):
            fit(training)

    def test_later_coordinate_units_must_match_layout(self):
        """This test aims to verify that fit_trajectory_max_abs rejects incompatible coordinate units.

        Test ID: LN19
        Given: The second training record declares milliseconds where the layout declares seconds.
        When: Fit channel scales.
        Expect: ValueError names train-b and the layout mismatch.
        Why: Normalization should preserve the shared physical schema used by downstream batching.
        """
        changed = {"time": "ms", "x": "m", "y": "m"}
        training, _ = fixture(
            (
                record(TRAIN[0], [[1, 2]] * 3),
                record(TRAIN[1], [[1, 2]] * 3, coordinate_units=changed),
            )
        )
        with self.assertRaisesRegex(ValueError, "train-b.*layout"):
            fit(training)

    def test_physical_coordinates_and_times_can_vary(self):
        """This test aims to verify that fit_trajectory_max_abs does not require identical sample grids.

        Test ID: LN20
        Given: Equal shapes and units but different physical timestamps and translated x coordinates.
        When: Fit the two training trajectories.
        Expect: Channel scales are computed normally as three and five.
        Why: Batch layout agreement does not imply equal physical coordinates between trajectories.
        """
        training, _ = fixture(
            (
                record(TRAIN[0], [[1, 2]] * 3),
                record(TRAIN[1], [[3, -5]] * 3, times=[10, 20, 40], x_offset=7),
            )
        )
        torch.testing.assert_close(fit(training), torch.tensor([3.0, 5.0]))

    def test_reader_failure_propagates_unchanged(self):
        """This test aims to verify that fit_trajectory_max_abs propagates source failures.

        Test ID: LN21
        Given: A reader that raises a specific RuntimeError on train-b after train-a succeeds.
        When: Fit the training role.
        Expect: The same exception object reaches the caller and no partial scale is returned.
        Why: Corrupt or unavailable data must not silently produce an incomplete training statistic.
        """
        training, reader = fixture()
        failure = RuntimeError("source unavailable")
        reader.errors["train-b"] = failure
        with self.assertRaises(RuntimeError) as raised:
            fit(training)
        self.assertIs(raised.exception, failure)

    def test_reader_index_error_is_not_iteration_exhaustion(self):
        """This test aims to verify that fit_trajectory_max_abs preserves reader IndexError failures.

        Test ID: LN22
        Given: The second declared training record raises IndexError within its reader.
        When: Fit the dataset.
        Expect: The original IndexError propagates instead of returning first-record statistics.
        Why: Source indexing errors must not be mistaken for the end of a dataset.
        """
        training, reader = fixture()
        failure = IndexError("missing native trajectory")
        reader.errors["train-b"] = failure
        with self.assertRaises(IndexError) as raised:
            fit(training)
        self.assertIs(raised.exception, failure)

    def test_scale_stays_on_cpu_under_a_non_cpu_default(self):
        """This test aims to verify that fit_trajectory_max_abs explicitly places statistics on CPU.

        Test ID: LN23
        Given: CPU source arrays while Torch's default allocation device is meta.
        When: Fit the dataset inside that device context.
        Expect: The resulting real CPU tensor still contains nine and eight.
        Why: Source preparation must not inherit a training device default or require accelerator allocation.
        """
        training, _ = fixture()
        with torch.device("meta"):
            actual = fit(training)
        torch.testing.assert_close(actual, torch.tensor([9.0, 8.0]))
        self.assertEqual(actual.device.type, "cpu")

    def test_native_official_membership_controls_well_scales(self):
        """This test aims to verify that native Well train membership alone controls fitted scales.

        Test ID: LN24
        Given: Native train files peak at nine while valid and test files peak at ninety and one hundred eighty.
        When: Index official roles, fit only train, and apply its scale to separately loaded held-out trajectories.
        Expect: The scale is nine, reads during fitting match official train exactly, and held-out peaks normalize to ten and twenty.
        Why: External-source integration must preserve official split isolation through actual HDF5 loading and adaptation.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_native(root / "data" / "train" / "tiny.h5", [[-2, 3, 6], [-9, 1, 4]])
            write_native(root / "data" / "valid" / "tiny.h5", [[90, 18, 27]])
            write_native(root / "data" / "test" / "tiny.h5", [[-180, 36, 45]])
            collection = index_well(
                WellSourceConfig(
                    source_id="native-fixture",
                    dataset_id="normalization-fixture",
                    dataset_name="helmholtz_staircase",
                    data_path=root,
                )
            )
            calls = []

            def read(record_id):
                calls.append(record_id)
                return collection.read(record_id)

            native_layout = TrajectoryLayout(
                (3, 1, 2, 1), (Channel("state", None, None),), (None, None, None)
            )
            training = TrajectoryDataset(collection.membership.train, read, TASK)
            scale = fit(
                training, membership=collection.membership, layout=native_layout
            )
            torch.testing.assert_close(scale, torch.tensor([9.0]))
            self.assertEqual(
                calls, [ref.record_id for ref in collection.membership.train]
            )
            for role, peak in (("val", 10.0), ("test", 20.0)):
                heldout = TrajectoryDataset(
                    getattr(collection.membership, role), collection.read, TASK
                )
                values = torch.from_numpy(heldout[0].values).unsqueeze(0)
                self.assertEqual(float(normalize(values, scale).abs().max()), peak)

    def test_fitting_shares_the_adapter_values_with_torch(self):
        """This test aims to verify that fit_trajectory_max_abs avoids an extra NumPy-to-Torch array copy.

        Test ID: LN28
        Given: Captured actual adapter output arrays and a wrapper around Torch's NumPy conversion.
        When: Fit the dataset and observe each conversion's operand and storage pointer.
        Expect: Torch receives the original adapter array and shares its data address for each record.
        Why: Eliminating a full trajectory copy reduces fitting memory and preparation overhead.
        """
        training, _ = fixture()
        current = []
        converted = []
        from_numpy = torch.from_numpy

        def capture(item, task):
            trajectory = adapt_record(item, task)
            current[:] = [trajectory.values]
            return trajectory

        def convert(values):
            self.assertIs(values, current[0])
            tensor = from_numpy(values)
            self.assertEqual(tensor.data_ptr(), values.__array_interface__["data"][0])
            converted.append(values.shape)
            current.clear()
            return tensor

        with (
            patch("operatorbench.data.trajectories.adapt_record", side_effect=capture),
            patch(
                "operatorbench.data.normalization.torch.from_numpy", side_effect=convert
            ),
        ):
            fit(training)
        self.assertEqual(converted, [LAYOUT.shape, LAYOUT.shape])

    def test_fitted_scale_is_independent_of_unchanged_trajectory_storage(self):
        """This test aims to verify that fit_trajectory_max_abs owns its output storage.

        Test ID: LN29
        Given: Captured adapter arrays and snapshots taken before fitting reduces them.
        When: Fit scales and then overwrite the returned scale tensor.
        Expect: Every adapted array remains equal to its original snapshot throughout.
        Why: Fitting and subsequent use of the scale must not modify physical trajectories.
        """
        training, _ = fixture()
        arrays = []

        def capture(item, task):
            trajectory = adapt_record(item, task)
            arrays.append((trajectory.values, trajectory.values.copy()))
            return trajectory

        with patch("operatorbench.data.trajectories.adapt_record", side_effect=capture):
            scale = fit(training)
        for values, original in arrays:
            np.testing.assert_array_equal(values, original)
        scale.fill_(12345)
        for values, original in arrays:
            np.testing.assert_array_equal(values, original)


class EagerReductionCompatibilityTests(unittest.TestCase):
    def test_eager_extrema_reject_both_signs_of_infinity(self):
        """This test aims to verify that fit_max_abs rejects infinite signed extrema.

        Test ID: LN30
        Given: Otherwise finite two-channel tensors with either positive or negative infinity.
        When: Fit the eager channel scales.
        Expect: A finite-value ValueError is raised for either sign.
        Why: Checking reduced extrema must retain the full finite-input contract.
        """
        for invalid in (float("inf"), float("-inf")):
            values = torch.tensor([1.0, invalid]).reshape(1, 1, 1, 1, 2)
            with (
                self.subTest(value=invalid),
                self.assertRaisesRegex(ValueError, "finite"),
            ):
                fit_max_abs(values)

    def test_eager_fit_preserves_float64_precision(self):
        """This test aims to verify that fit_max_abs preserves double-precision input scales.

        Test ID: LN25
        Given: Float64 channel values one plus two to the minus forty and minus eight.
        When: Fit eager channel scales.
        Expect: The float64 result preserves the sub-float32 increment exactly.
        Why: Sharing the streaming reduction must not narrow existing generated-data statistics.
        """
        exact = 1.0 + 2.0**-40
        values = torch.tensor([exact, -8.0], dtype=torch.float64).reshape(1, 1, 1, 1, 2)
        actual = fit_max_abs(values)
        torch.testing.assert_close(
            actual, torch.tensor([exact, 8.0], dtype=torch.float64), rtol=0, atol=0
        )

    def test_eager_fit_accepts_noncontiguous_channel_last_tensors(self):
        """This test aims to verify that fit_max_abs correctly reduces noncontiguous eager tensors.

        Test ID: LN26
        Given: Two channels with signed extrema minus nine and eight in a tensor with transposed spatial axes.
        When: Fit its channel scales.
        Expect: The result remains nine and eight without depending on contiguous spatial storage.
        Why: Existing eager callers can pass channel-last views whose flattening requires a copy.
        """
        values = (
            torch.tensor([[-9.0, 2.0], [3.0, 8.0], [4.0, -1.0], [2.0, 5.0]])
            .reshape(1, 1, 2, 2, 2)
            .transpose(2, 3)
        )
        self.assertFalse(values.is_contiguous())
        torch.testing.assert_close(fit_max_abs(values), torch.tensor([9.0, 8.0]))

    def test_eager_fit_does_not_retain_an_autograd_graph(self):
        """This test aims to verify that fit_max_abs detaches training statistics from autograd.

        Test ID: LN27
        Given: A gradient-tracked training tensor with channel values minus three and eight.
        When: Fit eager scales.
        Expect: Correct scales have no gradient requirement or gradient function and the input remains unchanged.
        Why: Dataset statistics must not keep a training graph alive or change source ownership.
        """
        values = torch.tensor([-3.0, 8.0], requires_grad=True).reshape(1, 1, 1, 1, 2)
        actual = fit_max_abs(values)
        torch.testing.assert_close(actual, torch.tensor([3.0, 8.0]))
        self.assertFalse(actual.requires_grad)
        self.assertIsNone(actual.grad_fn)
        torch.testing.assert_close(
            values.detach().reshape(-1), torch.tensor([-3.0, 8.0])
        )


if __name__ == "__main__":
    unittest.main()
