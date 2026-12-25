"""Check on-demand forecast batching, fixed schemas and actual worker behavior."""

from dataclasses import FrozenInstanceError, replace
import gc
import multiprocessing
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from datum.config import WellSourceConfig
from datum.records import Field, Record
from datum.sources.well import index_well
from datum.splits import RecordRef
from operatorbench.data.batches import TrajectoryLayout, make_trajectory_loaders
from operatorbench.data.data_config import ForecastConfig
from operatorbench.data.trajectories import Channel, TrajectoryDataset, adapt_record


class SpecReader:
    """Build records from small picklable declarations and count local reads."""

    def __init__(self, specs=None, *, report_pid=False):
        self.specs = {} if specs is None else specs
        self.report_pid = report_pid
        self.calls = []

    def __call__(self, record_id):
        self.calls.append(record_id)
        spec = self.specs.get(record_id, {})
        if "error" in spec:
            raise RuntimeError(spec["error"])
        number = int(record_id.rsplit("-", 1)[1])
        shape = spec.get("shape", (4, 2, 3))
        offset = os.getpid() if self.report_pid else number * 1000
        values = np.empty(shape, dtype=np.float32)
        for t in range(shape[0]):
            for x in range(shape[1]):
                for y in range(shape[2]):
                    values[t, x, y] = offset + 100 * t + 10 * x + y
        components = spec.get("components")
        axes = ("time", "x", "y")
        options = {}
        if components is not None:
            values = np.stack(
                [values + index * 30 for index in range(len(components))], axis=-1
            )
            axes += ("component",)
            options = {"channel_axis": "component", "channel_names": components}
        field = Field(
            values,
            axes,
            evolution_axis="time",
            coordinates={
                "time": np.asarray(
                    spec.get("times", np.arange(shape[0])), dtype=np.float64
                ),
                "x": np.asarray(spec.get("x", np.arange(shape[1]))),
                "y": np.asarray(spec.get("y", np.arange(shape[2]))),
            },
            coordinate_units=spec.get(
                "coordinate_units", {"time": "s", "x": "m", "y": "m"}
            ),
            unit=spec.get("unit", "Pa"),
            **options,
        )
        return Record(
            record_id=record_id,
            group_id=spec.get("group_id", f"group-{number}"),
            source_id="fixture",
            fields={"state": field},
        )


def task(**changes):
    options = {"fields": ("state",), "history": 1, "frames": 3}
    options.update(changes)
    return ForecastConfig(**options)


def layout(**changes):
    options = {
        "shape": (3, 2, 3, 1),
        "channels": (Channel("state", None, "Pa"),),
        "coordinate_units": ("s", "m", "m"),
    }
    options.update(changes)
    return TrajectoryLayout(**options)


def roles(reader=None, *, counts=(4, 3, 2), forecast=None):
    reader = SpecReader() if reader is None else reader
    forecast = task() if forecast is None else forecast
    result = {}
    start = 0
    for name, count in zip(("train", "val", "test"), counts):
        references = tuple(
            RecordRef(f"record-{i}", f"group-{i}") for i in range(start, start + count)
        )
        result[name] = TrajectoryDataset(references, reader, forecast)
        start += count
    return result, reader


def loaders(datasets=None, **changes):
    datasets = roles()[0] if datasets is None else datasets
    options = {"layout": layout(), "batch_size": 2, "workers": 0, "seed": 19}
    options.update(changes)
    return make_trajectory_loaders(**datasets, **options)


def observed_ids(loader):
    """Recover record identities from the fixture's independently encoded values."""
    return [
        int(value / 1000) for context, _ in loader for value in context[:, 0, 0, 0, 0]
    ]


def write_well(path, offset):
    """Write two scalar trajectories with sample-dependent physical times."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.empty((2, 3, 2, 3), dtype=np.float32)
    for sample in range(2):
        for t in range(3):
            for x in range(2):
                for y in range(3):
                    values[sample, t, x, y] = (
                        offset + 1000 * sample + 100 * t + 10 * x + y
                    )
    with h5py.File(path, "w") as handle:
        handle.attrs["dataset_name"] = "helmholtz_staircase"
        handle.attrs["n_spatial_dims"] = 2
        handle.attrs["n_trajectories"] = 2
        handle.attrs["grid_type"] = "cartesian"
        dimensions = handle.create_group("dimensions")
        dimensions.attrs["spatial_dims"] = ["x", "y"]
        for name, coordinates, varying in (
            ("time", [[0, 0.25, 0.75], [1, 3, 7]], True),
            ("x", [-1, 2], False),
            ("y", [0, 2, 5], False),
        ):
            dataset = dimensions.create_dataset(name, data=coordinates)
            dataset.attrs["sample_varying"] = varying
        for name in ("t0_fields", "t1_fields", "t2_fields", "scalars"):
            group = handle.create_group(name)
            group.attrs["field_names"] = np.array(
                ["state"] if name == "t0_fields" else [], dtype=h5py.string_dtype()
            )
            if name == "t0_fields":
                field = group.create_dataset("state", data=values)
                field.attrs["sample_varying"] = True
                field.attrs["time_varying"] = True
                field.attrs["dim_varying"] = [True, True]
        handle.create_group("boundary_conditions")


def well_roles(root):
    """Index local native fixtures and preserve their exact role references."""
    for native, offset in (("train", 0), ("valid", 10000), ("test", 20000)):
        write_well(root / "data" / native / "tiny.h5", offset)
    collection = index_well(
        WellSourceConfig(
            source_id="well-fixture",
            dataset_id="fixture",
            dataset_name="helmholtz_staircase",
            data_path=root,
        )
    )
    datasets = {
        role: TrajectoryDataset(
            getattr(collection.membership, role), collection.read, task()
        )
        for role in ("train", "val", "test")
    }
    declared = layout(
        channels=(Channel("state", None, None),), coordinate_units=(None, None, None)
    )
    return collection, datasets, declared


class LayoutTests(unittest.TestCase):
    def test_layout_copies_ordered_declarations(self):
        """This test aims to verify that TrajectoryLayout snapshots caller declarations.

        Test ID: LB01
        Given: Mutable shape, channel and coordinate-unit lists describing one scalar.
        When: Construct a layout and then change those lists.
        Expect: The layout retains the original tuples and cannot be reassigned.
        Why: Worker schemas must not change through external container mutation.
        """
        shape, channels, units = (
            [3, 2, 3, 1],
            [Channel("state", None, "Pa")],
            ["s", "m", "m"],
        )
        result = TrajectoryLayout(shape, channels, units)
        shape[0], channels[0], units[0] = 9, Channel("other", None, None), None
        self.assertEqual(result.shape, (3, 2, 3, 1))
        self.assertEqual(result.channels, (Channel("state", None, "Pa"),))
        self.assertEqual(result.coordinate_units, ("s", "m", "m"))
        with self.assertRaises(FrozenInstanceError):
            result.shape = (9, 2, 3, 1)

    def test_layout_requires_four_positive_python_integer_dimensions(self):
        """This test aims to verify that TrajectoryLayout validates tensor dimensions.

        Test ID: LB02
        Given: Wrong-rank, zero, negative, boolean, float and NumPy-integer shapes.
        When: Construct layouts from those declarations.
        Expect: Each raises TypeError or ValueError before any data loading.
        Why: Explicit tensor sizes must leave a history and at least one target frame.
        """
        for shape in (
            (3, 2, 3),
            (1, 2, 3, 1),
            (3, 0, 3, 1),
            (3, -1, 3, 1),
            (3, True, 3, 1),
            (3, 2.0, 3, 1),
            (3, np.int64(2), 3, 1),
        ):
            with self.subTest(shape=shape), self.assertRaises((TypeError, ValueError)):
                layout(shape=shape)

    def test_layout_channel_count_matches_tensor_width(self):
        """This test aims to verify that TrajectoryLayout accounts for every tensor channel.

        Test ID: LB03
        Given: Shape declares two channels but metadata describes only one.
        When: Construct the layout.
        Expect: ValueError rejects the incomplete channel declaration.
        Why: Unlabelled output channels can silently mix scientific variables.
        """
        with self.assertRaises(ValueError):
            layout(shape=(3, 2, 3, 2))

    def test_layout_rejects_duplicate_channel_identity(self):
        """This test aims to verify that TrajectoryLayout requires distinct channel identities.

        Test ID: LB04
        Given: Two channels share field and component but declare different units.
        When: Construct a two-channel layout.
        Expect: ValueError rejects duplicate scientific channel identity.
        Why: Units cannot make repeated copies of a field component distinct variables.
        """
        with self.assertRaises(ValueError):
            layout(
                shape=(3, 2, 3, 2),
                channels=(Channel("state", "x", "Pa"), Channel("state", "x", None)),
            )

    def test_layout_validates_channel_names_and_units(self):
        """This test aims to verify that TrajectoryLayout rejects malformed channel metadata.

        Test ID: LB05
        Given: Non-Channel objects or channels with blank or non-string names and units.
        When: Construct one-channel layouts.
        Expect: TypeError or ValueError rejects each malformed declaration.
        Why: A fixed schema must carry usable field names and honest units.
        """
        for channel in (
            None,
            ("state", None, "Pa"),
            Channel(" ", None, "Pa"),
            Channel("state", "", "Pa"),
            Channel("state", 2, "Pa"),
            Channel("state", None, " "),
            Channel("state", None, 2),
        ):
            with (
                self.subTest(channel=channel),
                self.assertRaises((TypeError, ValueError)),
            ):
                layout(channels=(channel,))

    def test_layout_requires_three_valid_coordinate_units(self):
        """This test aims to verify that TrajectoryLayout validates physical coordinate units.

        Test ID: LB06
        Given: Two units, blank units or a non-string unit.
        When: Construct a layout with each coordinate declaration.
        Expect: TypeError or ValueError rejects it, while three unknown units are allowed.
        Why: Time and both spatial axes need explicit known or unknown unit metadata.
        """
        for units in (("s", "m"), ("", "m", "m"), ("s", 1, "m")):
            with self.subTest(units=units), self.assertRaises((TypeError, ValueError)):
                layout(coordinate_units=units)
        self.assertEqual(
            layout(coordinate_units=(None, None, None)).coordinate_units,
            (None, None, None),
        )

    def test_from_trajectory_extracts_metadata_without_scanning_values(self):
        """This test aims to verify that TrajectoryLayout.from_trajectory only extracts metadata.

        Test ID: LB07
        Given: An adapted trajectory whose array scan dependency deliberately raises.
        When: Derive its layout with numpy.isfinite disabled.
        Expect: Shape, channels and coordinate units match the explicit declaration.
        Why: Reading a reference trajectory once must not trigger another full-array validation.
        """
        trajectory = adapt_record(SpecReader()("record-0"), task())
        with patch(
            "numpy.isfinite", side_effect=AssertionError("unexpected array scan")
        ):
            actual = TrajectoryLayout.from_trajectory(trajectory)
        self.assertEqual(actual, layout())

    def test_from_trajectory_requires_float32_four_dimensional_values(self):
        """This test aims to verify that TrajectoryLayout.from_trajectory validates array representation.

        Test ID: LB08
        Given: Trajectories altered to contain float64, rank-three or non-array values.
        When: Extract their layouts.
        Expect: TypeError or ValueError rejects each representation.
        Why: Batching must not hide a dtype conversion or guess missing axes.
        """
        trajectory = adapt_record(SpecReader()("record-0"), task())
        for values in (
            trajectory.values.astype(np.float64),
            trajectory.values[..., 0],
            [],
        ):
            with (
                self.subTest(values=type(values).__name__),
                self.assertRaises((TypeError, ValueError)),
            ):
                TrajectoryLayout.from_trajectory(replace(trajectory, values=values))


class LazyBatchTests(unittest.TestCase):
    def test_construction_reads_no_records(self):
        """This test aims to verify that make_trajectory_loaders does not infer layouts by reading.

        Test ID: LB09
        Given: Three explicit role datasets with a reader recording every call.
        When: Build loaders and inspect their lengths and sampler indices.
        Expect: No reader call occurs and all declared samples remain present.
        Why: A large external collection must not be materialized during loader setup.
        """
        datasets, reader = roles()
        result = loaders(datasets)
        self.assertEqual(
            [len(getattr(result, role).dataset) for role in datasets], [4, 3, 2]
        )
        self.assertEqual(list(result.val.sampler), [0, 1, 2])
        self.assertEqual(reader.calls, [])

    def test_each_sample_reads_once_and_splits_exact_frames(self):
        """This test aims to verify that lazy batches read one record for each requested sample.

        Test ID: LB10
        Given: Validation records four and five encode record, time and spatial indices.
        When: Read one batch with two history frames and three total frames.
        Expect: Two reads produce exact independent context and target tensors.
        Why: Context and targets must share one record read and preserve every selected value.
        """
        datasets, reader = roles(forecast=task(history=2))
        context, targets = next(iter(loaders(datasets).val))
        self.assertEqual(reader.calls, ["record-4", "record-5"])
        expected = np.empty((2, 3, 2, 3, 1), dtype=np.float32)
        for sample in range(2):
            for t in range(3):
                for x in range(2):
                    for y in range(3):
                        expected[sample, t, x, y, 0] = (
                            (sample + 4) * 1000 + t * 100 + x * 10 + y
                        )
        torch.testing.assert_close(context, torch.from_numpy(expected[:, :2]))
        torch.testing.assert_close(targets, torch.from_numpy(expected[:, 2:]))

    def test_single_sample_tensor_views_share_adapted_array_storage(self):
        """This test aims to verify that lazy batch samples avoid a second trajectory copy.

        Test ID: LB11
        Given: A loader dataset and the actual trajectory returned by adapt_record.
        When: Fetch one sample before DataLoader collation while retaining that trajectory.
        Expect: Both tensors share its values array's storage with the correct target offset.
        Why: Conversion should reuse the adapter's float32 allocation on the hot path.
        """
        batch_dataset = loaders().val.dataset
        adapted = []

        def capture(record, forecast):
            trajectory = adapt_record(record, forecast)
            adapted.append(trajectory)
            return trajectory

        with patch("operatorbench.data.trajectories.adapt_record", side_effect=capture):
            context, targets = batch_dataset[0]
        self.assertEqual(len(adapted), 1)
        values = adapted[0].values
        pointer = values.__array_interface__["data"][0]
        self.assertEqual(context.untyped_storage().data_ptr(), pointer)
        self.assertEqual(targets.untyped_storage().data_ptr(), pointer)
        self.assertEqual(targets.storage_offset(), 6)
        self.assertTrue(np.shares_memory(context.numpy(), values))
        self.assertTrue(np.shares_memory(targets.numpy(), values))

    def test_repeated_access_rereads_without_a_hidden_cache(self):
        """This test aims to verify that lazy batches do not cache adapted trajectories.

        Test ID: LB12
        Given: A validation dataset backed by a call-recording reader.
        When: Fetch the same sample twice.
        Expect: The same record ID is read twice and distinct tensor storage is returned.
        Why: An implicit epoch cache would make memory grow with the entire collection.
        """
        datasets, reader = roles()
        dataset = loaders(datasets).val.dataset
        first, _ = dataset[0]
        second, _ = dataset[0]
        self.assertEqual(reader.calls, ["record-4", "record-4"])
        self.assertNotEqual(first.data_ptr(), second.data_ptr())

    def test_partial_batches_preserve_all_role_members(self):
        """This test aims to verify that lazy loaders preserve partial batches and role membership.

        Test ID: LB13
        Given: Roles have four, three and two records with batch size three.
        When: Iterate every loader.
        Expect: Train visits zero through three once and evaluation keeps its original order.
        Why: Native official split sizes must not be balanced, padded or truncated.
        """
        result = loaders(batch_size=3)
        self.assertCountEqual(observed_ids(result.train), [0, 1, 2, 3])
        self.assertEqual(observed_ids(result.val), [4, 5, 6])
        self.assertEqual(observed_ids(result.test), [7, 8])
        self.assertEqual([len(context) for context, _ in result.val], [3])
        self.assertEqual([len(context) for context, _ in result.train], [3, 1])

    def test_cross_role_record_overlap_fails_before_reads(self):
        """This test aims to verify that lazy loader setup rejects shared records across roles.

        Test ID: LB14
        Given: Validation includes a training record reference.
        When: Construct loaders.
        Expect: ValueError names overlapping records and the reader remains unused.
        Why: On-demand access must not postpone split-leakage checks until training.
        """
        datasets, reader = roles()
        datasets["val"] = replace(
            datasets["val"], references=(datasets["train"].references[0],)
        )
        with self.assertRaisesRegex(ValueError, "record"):
            loaders(datasets)
        self.assertEqual(reader.calls, [])

    def test_cross_role_group_overlap_fails_before_reads(self):
        """This test aims to verify that lazy loader setup rejects related groups across roles.

        Test ID: LB15
        Given: Distinct training and validation records share group-zero.
        When: Construct loaders.
        Expect: ValueError identifies group overlap before calling the reader.
        Why: Distinct file or record identities do not establish scientific independence.
        """
        datasets, reader = roles()
        datasets["val"] = replace(
            datasets["val"], references=(RecordRef("record-4", "group-0"),)
        )
        with self.assertRaisesRegex(ValueError, "group"):
            loaders(datasets)
        self.assertEqual(reader.calls, [])

    def test_related_records_within_one_role_remain_allowed(self):
        """This test aims to verify that lazy loaders permit a group to contain multiple records.

        Test ID: LB16
        Given: Two training references share one group but no evaluation group overlaps.
        When: Build loaders and visit training.
        Expect: Every training record appears once without a group-uniqueness restriction.
        Why: Related fragments are safe when their scientific group stays within one role.
        """
        reader = SpecReader({"record-1": {"group_id": "group-0"}})
        datasets, _ = roles(reader)
        refs = list(datasets["train"].references)
        refs[1] = RecordRef("record-1", "group-0")
        datasets["train"] = replace(datasets["train"], references=refs)
        self.assertCountEqual(observed_ids(loaders(datasets).train), [0, 1, 2, 3])

    def test_roles_require_the_same_forecast_task(self):
        """This test aims to verify that lazy loaders reject inconsistent role tasks.

        Test ID: LB17
        Given: Validation has history two while other roles have history one.
        When: Construct loaders.
        Expect: ValueError rejects differing tasks before any record reads.
        Why: All roles of an experiment must evaluate the same forecast problem.
        """
        datasets, reader = roles()
        datasets["val"] = replace(datasets["val"], task=task(history=2))
        with self.assertRaises(ValueError):
            loaders(datasets)
        self.assertEqual(reader.calls, [])

    def test_layout_frame_count_matches_the_forecast_task(self):
        """This test aims to verify that lazy loaders require the declared task frame count.

        Test ID: LB18
        Given: The task selects three frames but layout declares four.
        When: Construct loaders.
        Expect: ValueError rejects the declaration before any read.
        Why: The tensor contract must not silently override configured frame selection.
        """
        datasets, reader = roles()
        with self.assertRaises(ValueError):
            loaders(datasets, layout=layout(shape=(4, 2, 3, 1)))
        self.assertEqual(reader.calls, [])

    def test_layout_field_groups_follow_task_order(self):
        """This test aims to verify that lazy loaders require ordered contiguous field channels.

        Test ID: LB19
        Given: A task selects fields a,b while layouts declare b,a or a,b,a channels.
        When: Construct loaders for each declaration.
        Expect: ValueError rejects each layout before reading records.
        Why: Component packing must follow complete selected fields in their configured order.
        """
        datasets, reader = roles(forecast=task(fields=("a", "b")))
        for names in (("b", "a"), ("a", "b", "a")):
            channels = tuple(
                Channel(name, str(index), None) for index, name in enumerate(names)
            )
            with self.subTest(names=names), self.assertRaises(ValueError):
                loaders(
                    datasets,
                    layout=layout(shape=(3, 2, 3, len(names)), channels=channels),
                )
        self.assertEqual(reader.calls, [])

    def test_each_role_rejects_mismatched_shape_on_access(self):
        """This test aims to verify that every lazy role validates each accessed tensor shape.

        Test ID: LB20
        Given: Each role in turn has a second record with a different spatial width.
        When: Read its valid first sample followed by its mismatched second sample.
        Expect: ValueError identifies the offending record before returning that sample.
        Why: A schema check cannot be limited to the first batch or the training role.
        """
        for role, number in (("train", 1), ("val", 5), ("test", 8)):
            with self.subTest(role=role):
                reader = SpecReader({f"record-{number}": {"shape": (4, 2, 4)}})
                datasets, _ = roles(reader)
                dataset = getattr(loaders(datasets), role).dataset
                dataset[0]
                with self.assertRaisesRegex(ValueError, f"record-{number}"):
                    dataset[1]

    def test_channel_semantics_are_checked_across_separate_batches(self):
        """This test aims to verify that lazy batches enforce semantic channel identity.

        Test ID: LB21
        Given: Equal-sized vector records reverse x,y component order after the first sample.
        When: Iterate validation with batch size one and a declared x,y layout.
        Expect: The first batch succeeds and the second raises an error naming record-five.
        Why: Identical tensor shapes do not prevent components being silently interchanged.
        """
        specs = {f"record-{i}": {"components": ("x", "y")} for i in range(9)}
        specs["record-5"]["components"] = ("y", "x")
        datasets, _ = roles(SpecReader(specs))
        declared = layout(
            shape=(3, 2, 3, 2),
            channels=(Channel("state", "x", "Pa"), Channel("state", "y", "Pa")),
        )
        iterator = iter(loaders(datasets, layout=declared, batch_size=1).val)
        next(iterator)
        with self.assertRaisesRegex(ValueError, "record-5"):
            next(iterator)

    def test_channel_units_are_checked_on_every_access(self):
        """This test aims to verify that lazy batches reject an unexpected physical field unit.

        Test ID: LB22
        Given: A later validation scalar declares kPa while layout declares Pa.
        When: Read validation samples in separate batches.
        Expect: The second batch raises ValueError naming record-five.
        Why: Equal channel names must not allow values expressed in incompatible units.
        """
        datasets, _ = roles(SpecReader({"record-5": {"unit": "kPa"}}))
        iterator = iter(loaders(datasets, batch_size=1).val)
        next(iterator)
        with self.assertRaisesRegex(ValueError, "record-5"):
            next(iterator)

    def test_coordinate_units_are_checked_on_every_access(self):
        """This test aims to verify that lazy batches reject unexpected coordinate units.

        Test ID: LB23
        Given: A later validation record uses milliseconds where the layout declares seconds.
        When: Read validation samples in separate batches.
        Expect: The second batch raises ValueError naming record-five.
        Why: Variable observation times remain meaningful only when their units are preserved.
        """
        datasets, _ = roles(
            SpecReader(
                {"record-5": {"coordinate_units": {"time": "ms", "x": "m", "y": "m"}}}
            )
        )
        iterator = iter(loaders(datasets, batch_size=1).val)
        next(iterator)
        with self.assertRaisesRegex(ValueError, "record-5"):
            next(iterator)

    def test_physical_coordinate_values_may_vary_between_records(self):
        """This test aims to verify that lazy loaders allow sample-specific physical coordinates.

        Test ID: LB24
        Given: Equal tensor sizes and units but different uneven times and spatial coordinates.
        When: Batch the validation records together.
        Expect: Both records retain exact stored values without rejection or interpolation.
        Why: Helmholtz and other external trajectories need not share one global time cadence.
        """
        datasets, _ = roles(
            SpecReader(
                {"record-5": {"times": [3, 4, 8, 20], "x": [-4, 9], "y": [7, 2, -3]}}
            )
        )
        context, targets = next(iter(loaders(datasets).val))
        self.assertEqual(context[:, 0, 0, 0, 0].tolist(), [4000, 5000])
        self.assertEqual(targets[:, :, 0, 0, 0].tolist(), [[4100, 4200], [5100, 5200]])

    def test_reader_failure_propagates_from_the_requested_sample(self):
        """This test aims to verify that lazy loaders preserve source read failures.

        Test ID: LB25
        Given: The second validation reader call deliberately raises a distinctive I/O error.
        When: Consume two separate validation batches.
        Expect: The first succeeds and the original failure propagates on the second.
        Why: Corrupt external records must not be skipped or replaced with cached samples.
        """
        datasets, reader = roles(
            SpecReader({"record-5": {"error": "fixture source unavailable"}})
        )
        iterator = iter(loaders(datasets, batch_size=1).val)
        next(iterator)
        with self.assertRaisesRegex(RuntimeError, "fixture source unavailable"):
            next(iterator)
        self.assertEqual(reader.calls, ["record-4", "record-5"])

    def test_distributed_ranks_cover_each_role_without_padding(self):
        """This test aims to verify that lazy distributed samplers partition complete roles.

        Test ID: LB26
        Given: Eight train and four records per evaluation role distributed over two ranks.
        When: Read both ranks with per-rank batch size three.
        Expect: Disjoint rank samples cover every role once, including partial batches.
        Why: Distributed training must not duplicate official records to pad a sampler.
        """
        datasets, _ = roles(counts=(8, 4, 4))
        ranks = [
            loaders(datasets, world_size=2, rank=rank, batch_size=3)
            for rank in range(2)
        ]
        for role, expected in (
            ("train", range(8)),
            ("val", range(8, 12)),
            ("test", range(12, 16)),
        ):
            observed = [observed_ids(getattr(rank, role)) for rank in ranks]
            self.assertTrue(set(observed[0]).isdisjoint(observed[1]))
            self.assertCountEqual(observed[0] + observed[1], expected)
        self.assertEqual([len(context) for context, _ in ranks[0].train], [3, 1])

    def test_nondivisible_distributed_setup_preserves_membership_without_reads(self):
        """This test aims to verify that lazy distributed setup pads execution using metadata.

        Test ID: LB27
        Given: Each role in turn has three records while the world size is two.
        When: Construct loaders.
        Expect: Each original role size is retained and no records are read during setup.
        Why: Padding changes execution assignments rather than native split membership.
        """
        for index, role in enumerate(("train", "val", "test")):
            counts = [4, 4, 4]
            counts[index] = 3
            datasets, reader = roles(counts=counts)
            with self.subTest(role=role):
                result = loaders(datasets, world_size=2)
                self.assertEqual(len(getattr(result, role).dataset), 3)
            self.assertEqual(reader.calls, [])

    def test_seed_and_epoch_reproduce_lazy_training_order(self):
        """This test aims to verify that lazy training order follows the shared seed and epoch.

        Test ID: LB28
        Given: Two independently built loaders with sixteen training records and the same seed.
        When: Compare epoch zero, then set epoch one on both loaders.
        Expect: Each epoch agrees across loaders, visits every record and changes permutation.
        Why: Reproducible shuffling must work independently of read timing and global RNG state.
        """
        datasets, _ = roles(counts=(16, 2, 2))
        first, second = loaders(datasets), loaders(datasets)
        zero = observed_ids(first.train)
        torch.manual_seed(999)
        self.assertEqual(zero, observed_ids(second.train))
        first.set_epoch(1)
        second.set_epoch(1)
        one = observed_ids(first.train)
        self.assertEqual(one, observed_ids(second.train))
        self.assertNotEqual(zero, one)
        self.assertCountEqual(one, range(16))


class LoaderOptionsTests(unittest.TestCase):
    def test_zero_worker_defaults_avoid_worker_only_options(self):
        """This test aims to verify that lazy zero-worker loaders use valid execution defaults.

        Test ID: LB29
        Given: Default zero-worker construction.
        When: Inspect the public DataLoader configuration and read validation.
        Expect: Persistence is false, prefetch is absent and all validation values are returned.
        Why: Worker-only options must not break ordinary in-process loading.
        """
        result = loaders()
        self.assertFalse(result.val.persistent_workers)
        self.assertIsNone(result.val.prefetch_factor)
        self.assertEqual(observed_ids(result.val), [4, 5, 6])

    def test_worker_defaults_enable_bounded_prefetch_and_persistence(self):
        """This test aims to verify that lazy worker defaults bound prefetched batches.

        Test ID: LB30
        Given: A picklable reader and two configured workers.
        When: Construct loaders without starting iteration.
        Expect: Public DataLoader options specify persistence and one prefetched batch per worker.
        Why: The training hot path should reuse workers without unbounded trajectory queues.
        """
        result = loaders(workers=2)
        self.assertTrue(result.train.persistent_workers)
        self.assertEqual(result.train.prefetch_factor, 1)

    def test_persistent_workers_must_be_boolean_and_require_workers(self):
        """This test aims to verify that lazy loader persistence has an explicit valid policy.

        Test ID: LB31
        Given: Nonboolean persistence values or enabled persistence with zero workers.
        When: Construct loaders.
        Expect: TypeError or ValueError rejects each invalid setting.
        Why: Ambiguous truthy settings or impossible persistent workers must fail at setup.
        """
        for options in (
            {"persistent_workers": 1},
            {"persistent_workers": "yes"},
            {"persistent_workers": True},
        ):
            with (
                self.subTest(options=options),
                self.assertRaises((TypeError, ValueError)),
            ):
                loaders(**options)

    def test_prefetch_factor_requires_a_positive_python_integer(self):
        """This test aims to verify that lazy loaders validate their prefetch bound.

        Test ID: LB32
        Given: Zero, negative, boolean and fractional prefetch factors.
        When: Construct loaders with each value.
        Expect: TypeError or ValueError rejects the setting.
        Why: Prefetch capacity must have an explicit finite positive batch count.
        """
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                loaders(prefetch_factor=value)

    def test_pin_memory_requires_boolean_and_is_forwarded(self):
        """This test aims to verify that lazy loader pinning is an explicit execution option.

        Test ID: LB33
        Given: True pinning and several nonboolean alternatives.
        When: Construct loaders.
        Expect: True reaches all public DataLoader pin_memory options and invalid types fail.
        Why: Device-transfer preparation must be configurable without implicit truth coercion.
        """
        result = loaders(pin_memory=True)
        self.assertTrue(
            all(getattr(result, name).pin_memory for name in ("train", "val", "test"))
        )
        for value in (1, "yes", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                loaders(pin_memory=value)

    def test_multiprocessing_context_requires_workers_and_available_method(self):
        """This test aims to verify that lazy loaders validate explicit multiprocessing methods.

        Test ID: LB34
        Given: A spawn context with zero workers or unavailable and non-string methods.
        When: Construct loaders.
        Expect: TypeError or ValueError rejects each invalid declaration.
        Why: Process startup must not silently substitute another execution method.
        """
        for options in (
            {"multiprocessing_context": "spawn"},
            {"workers": 1, "multiprocessing_context": "not-a-method"},
            {"workers": 1, "multiprocessing_context": 2},
        ):
            with (
                self.subTest(options=options),
                self.assertRaises((TypeError, ValueError)),
            ):
                loaders(**options)

    def test_spawn_rejects_unpicklable_reader_before_reads_or_workers(self):
        """This test aims to verify that spawn startup diagnoses an unpicklable reader early.

        Test ID: LB35
        Given: A local closure reader that cannot be pickled by Python multiprocessing.
        When: Build lazy loaders with one spawn worker.
        Expect: A clear TypeError mentions serialization or pickling without reading records.
        Why: Reader ownership limitations should fail before an opaque worker-start exception.
        """
        reader = SpecReader()

        def local_reader(record_id):
            return reader(record_id)

        datasets, _ = roles(local_reader)
        with self.assertRaisesRegex(TypeError, "(?i)pickl|serializ"):
            loaders(datasets, workers=1, multiprocessing_context="spawn")
        self.assertEqual(reader.calls, [])

    def test_batch_size_requires_a_positive_python_integer(self):
        """This test aims to verify that lazy loaders require a valid per-rank batch size.

        Test ID: LB36
        Given: Zero, negative, boolean and fractional batch sizes.
        When: Construct loaders for each declaration.
        Expect: TypeError or ValueError identifies batch_size before reading records.
        Why: Samples must be grouped into explicit nonempty batches.
        """
        for value in (0, -1, True, 1.5):
            datasets, reader = roles()
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "batch_size"),
            ):
                loaders(datasets, batch_size=value)
            self.assertEqual(reader.calls, [])

    def test_worker_count_requires_a_nonnegative_python_integer(self):
        """This test aims to verify that lazy loaders validate the worker count.

        Test ID: LB41
        Given: Negative, boolean and fractional worker counts.
        When: Construct loaders for each declaration.
        Expect: TypeError or ValueError identifies workers before reading records.
        Why: Parallel source reads need an explicit valid process count.
        """
        for value in (-1, True, 1.5):
            datasets, reader = roles()
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "workers"),
            ):
                loaders(datasets, workers=value)
            self.assertEqual(reader.calls, [])

    def test_shuffle_seed_requires_a_nonnegative_python_integer(self):
        """This test aims to verify that lazy loaders validate their shuffle seed.

        Test ID: LB42
        Given: Negative, boolean and fractional seeds.
        When: Construct loaders for each declaration.
        Expect: TypeError or ValueError identifies seed before reading records.
        Why: Training order must follow a reproducible explicit integer seed.
        """
        for value in (-1, True, 1.5):
            datasets, reader = roles()
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "seed"),
            ):
                loaders(datasets, seed=value)
            self.assertEqual(reader.calls, [])

    def test_world_size_requires_a_positive_python_integer(self):
        """This test aims to verify that lazy loaders validate the distributed world size.

        Test ID: LB43
        Given: Zero, negative, boolean and fractional world sizes.
        When: Construct loaders for each declaration.
        Expect: TypeError or ValueError identifies world_size before reading records.
        Why: Distributed coverage cannot be defined without a positive replica count.
        """
        for value in (0, -1, True, 1.5):
            datasets, reader = roles()
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "world_size"),
            ):
                loaders(datasets, world_size=value)
            self.assertEqual(reader.calls, [])

    def test_rank_requires_an_integer_inside_the_world(self):
        """This test aims to verify that lazy loaders validate the distributed rank.

        Test ID: LB44
        Given: Negative, boolean, fractional and out-of-range ranks for world size one.
        When: Construct loaders for each declaration.
        Expect: TypeError or ValueError identifies rank before reading records.
        Why: Every sampler must correspond to exactly one declared replica.
        """
        for value in (-1, True, 1.5, 1):
            datasets, reader = roles()
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "rank"),
            ):
                loaders(datasets, rank=value)
            self.assertEqual(reader.calls, [])

    def test_platform_default_spawn_also_checks_reader_serialization(self):
        """This test aims to verify that lazy loaders respect a spawn platform default.

        Test ID: LB45
        Given: A local unpicklable reader and a reported default start method of spawn.
        When: Construct worker loaders without an explicit multiprocessing context.
        Expect: TypeError diagnoses serialization before any reader call.
        Why: Omitting the context must not bypass preflight or silently force fork.
        """
        reader = SpecReader()

        def local_reader(record_id):
            return reader(record_id)

        datasets, _ = roles(local_reader)
        with patch(
            "operatorbench.data.batches.multiprocessing.get_start_method",
            return_value="spawn",
        ):
            with self.assertRaisesRegex(TypeError, "(?i)pickl|serializ"):
                loaders(datasets, workers=1)
        self.assertEqual(reader.calls, [])


class WorkerIntegrationTests(unittest.TestCase):
    def test_spawn_reader_produces_exact_values(self):
        """This test aims to verify that lazy loading works in a real spawned worker.

        Test ID: LB37
        Given: A top-level picklable reader and one explicitly spawned worker.
        When: Iterate the validation loader with persistence disabled.
        Expect: Records four, five and six retain their exact expected order and values.
        Why: A successful pickle preflight alone does not establish actual worker interoperability.
        """
        result = loaders(
            workers=1, multiprocessing_context="spawn", persistent_workers=False
        )
        self.assertEqual(observed_ids(result.val), [4, 5, 6])

    @unittest.skipUnless(
        "fork" in multiprocessing.get_all_start_methods(),
        "fork is unavailable on this platform",
    )
    def test_fork_reader_supports_unpicklable_generated_mapping(self):
        """This test aims to verify that fork workers support existing immutable generated records.

        Test ID: LB38
        Given: A mapping of real Datum records whose immutable metadata is not spawn-picklable.
        When: Read validation through an explicitly forked worker.
        Expect: All three expected record values are returned in order.
        Why: Reader serialization checks must respect the explicitly selected process method.
        """
        records = {f"record-{i}": SpecReader()(f"record-{i}") for i in range(9)}
        datasets, _ = roles(records.__getitem__)
        result = loaders(
            datasets,
            workers=1,
            multiprocessing_context="fork",
            persistent_workers=False,
        )
        self.assertEqual(observed_ids(result.val), [4, 5, 6])

    def test_persistent_workers_reuse_processes_across_epochs(self):
        """This test aims to verify that lazy persistent workers survive repeated epochs.

        Test ID: LB39
        Given: Two spawned workers whose readers encode their own process IDs in values.
        When: Fully iterate the same validation loader twice using default persistence.
        Expect: The same two nonparent process IDs appear in both epochs.
        Why: Reusing real readers avoids process startup overhead without timing-based assertions.
        """
        datasets, _ = roles(SpecReader(report_pid=True), counts=(4, 6, 2))
        result = loaders(
            datasets, workers=2, batch_size=1, multiprocessing_context="spawn"
        )
        try:
            epochs = []
            for _ in range(2):
                epochs.append(
                    [int(context[0, 0, 0, 0, 0]) for context, _ in result.val]
                )
            self.assertEqual(epochs[0], epochs[1])
            self.assertEqual(len(set(epochs[0])), 2)
            self.assertNotIn(os.getpid(), epochs[0])
        finally:
            del result
            gc.collect()

    def test_official_well_hdf5_roles_reach_lazy_batches(self):
        """This test aims to verify that native Well membership reaches on-demand batching intact.

        Test ID: LB40
        Given: Tiny local train, valid and test HDF5 files with distinct role-encoded values.
        When: Build role datasets from index_well and iterate their batch loaders.
        Expect: Each role contains only its exact native samples and frame values.
        Why: Synthetic adapters alone do not exercise the native HDF5 reader and official splits.
        """
        with tempfile.TemporaryDirectory(
            prefix="operatorbench-lazy-well-"
        ) as directory:
            collection, datasets, declared = well_roles(Path(directory))
            result = loaders(datasets, layout=declared, batch_size=1)
            for role, expected in (
                ("train", [0, 1]),
                ("val", [10, 11]),
                ("test", [20, 21]),
            ):
                self.assertCountEqual(observed_ids(getattr(result, role)), expected)
            context, targets = next(iter(result.val))
            self.assertEqual(context[0, 0, 1, 2, 0].item(), 10012)
            self.assertEqual(targets[0, :, 1, 2, 0].tolist(), [10112, 10212])
            self.assertEqual(
                collection.read(collection.membership.val[0].record_id).provenance[
                    "official_split"
                ],
                "valid",
            )

    @unittest.skipUnless(
        "fork" in multiprocessing.get_all_start_methods(),
        "fork is unavailable on this platform",
    )
    def test_fork_workers_read_well_files_on_demand(self):
        """This test aims to verify that actual fork workers can read native Well trajectories.

        Test ID: LB46
        Given: Official local HDF5 roles read through their WellCollection callback.
        When: Iterate validation using one explicitly forked worker.
        Expect: The native validation records ten and eleven arrive in order.
        Why: Large HDF5 sources need verified worker I/O, not only synthetic reader support.
        """
        with tempfile.TemporaryDirectory(
            prefix="operatorbench-lazy-well-worker-"
        ) as directory:
            _, datasets, declared = well_roles(Path(directory))
            result = loaders(
                datasets,
                layout=declared,
                workers=1,
                multiprocessing_context="fork",
                persistent_workers=False,
            )
            self.assertEqual(observed_ids(result.val), [10, 11])


if __name__ == "__main__":
    unittest.main()
