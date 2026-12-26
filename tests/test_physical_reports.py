"""Check observable reductions and repeated-run publication with numerical oracles."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from operatorbench.inference.physical_reports import (
    aggregate_physics,
    physical_comparison_plots,
    summarize_physics,
    validate_physics,
    write_physics_arrays,
)
from operatorbench.inference.seed_reports import aggregate_seed_reports, _metric_table

from test_seed_reports import report_fixture, write_json

SELECTION = {"dataset": "flow", "metrics": ["momentum"], "options": {}}
DESCRIPTOR = {
    "label": "X momentum",
    "unit": "kg m s^-1",
    "error_label": "Absolute momentum error",
    "error_unit": "kg m s^-1",
}


def records(errors=((1, 1), (1, 3)), offset=0):
    references = ([-2, -2], [2, 4])
    predictions = ([-1 + offset, -3 + offset], [3 + offset, 7 + offset])
    return [
        {
            "momentum_x": {
                **DESCRIPTOR,
                "prediction": prediction,
                "reference": reference,
                "error": error,
            }
        }
        for prediction, reference, error in zip(predictions, references, errors)
    ]


def attach_physics(reports):
    """Attach fixed Helmholtz amplitude references and distinct two-seed errors."""
    for seed_index, path in enumerate(reports.values()):
        report = json.loads((path / "metrics.json").read_text())
        errors = np.array([[1, 2, 3], [3, 6, 9]], dtype=np.float64) + 4 * seed_index
        reference = np.array([[1, 2, 3], [3, 4, 5]], dtype=np.float64)
        descriptor = {
            "label": "Pressure amplitude RMS",
            "unit": "native pressure",
            "error_label": "Pressure-amplitude RMS error",
            "error_unit": "native pressure",
        }
        supplied = [
            {
                "amplitude": {
                    **descriptor,
                    "prediction": reference[index] + errors[index],
                    "reference": reference[index],
                    "error": errors[index],
                }
            }
            for index in range(2)
        ]
        selection = {
            "dataset": "helmholtz_staircase",
            "metrics": ["amplitude"],
            "options": {},
        }
        summary, arrays = summarize_physics(selection, supplied)
        for model in report["models"].values():
            directory = Path(model["run_directory"]) / "evaluation"
            value = json.loads((directory / "metrics.json").read_text())
            value["physical_metrics"] = summary
            write_json(directory / "metrics.json", value)
            write_physics_arrays(directory, arrays)
            model["physical_metrics"] = summary
        write_json(path / "metrics.json", report)


def remove_physical_summaries(reports):
    """Disable declared diagnostics while retaining previous per-run NPZ artifacts."""
    for path in reports.values():
        report = json.loads((path / "metrics.json").read_text())
        for model in report["models"].values():
            directory = Path(model["run_directory"]) / "evaluation"
            value = json.loads((directory / "metrics.json").read_text())
            del value["physical_metrics"]
            del model["physical_metrics"]
            write_json(directory / "metrics.json", value)
        write_json(path / "metrics.json", report)


class PhysicalReductionTests(unittest.TestCase):
    def test_single_run_retains_signed_observables(self):
        """This test aims to verify that physical summaries retain signed momentum values.

        Test ID: PHYR01
        Given: Two trajectories with negative and positive prediction/reference momentum.
        When: Summarize their two forecast steps.
        Expect: Prediction means [1,2], trajectory SD [2,5] and final error 2 ± 1.
        Why: Observable signs must survive reporting while errors remain nonnegative.
        """
        summary, arrays = summarize_physics(SELECTION, records())
        metric = summary["metrics"]["momentum_x"]
        np.testing.assert_array_equal(metric["prediction_mean"], [1, 2])
        np.testing.assert_array_equal(metric["prediction_std"], [2, 5])
        np.testing.assert_array_equal(metric["reference_mean"], [0, 1])
        self.assertEqual(metric["final_error_mean"], 2)
        self.assertEqual(metric["final_error_std"], 1)
        self.assertEqual(metric["rollout_error_mean"], 1.5)
        self.assertEqual(metric["rollout_error_std"], 0.5)
        self.assertEqual(arrays["momentum_x"].shape, (3, 2, 2))

    def test_caller_data_is_copied(self):
        """This test aims to verify that physical reports own copied selection and arrays.

        Test ID: PHYR02
        Given: Mutable selection and per-trajectory curve lists.
        When: Summarize, then change both original containers.
        Expect: The saved selection and numerical arrays retain their supplied values.
        Why: Later caller mutation must not change a report's scientific declaration.
        """
        selection, supplied = deepcopy(SELECTION), records()
        summary, arrays = summarize_physics(selection, supplied)
        selection["metrics"].clear()
        supplied[0]["momentum_x"]["prediction"][0] = 900
        self.assertEqual(summary["selection"]["metrics"], ["momentum"])
        self.assertEqual(arrays["momentum_x"][0, 0, 0], -1)

    def test_disabled_selection_has_no_report(self):
        """This test aims to verify that an empty physical selection creates no summary.

        Test ID: PHYR03
        Given: A normalized selection with no metrics and no records.
        When: Request a physical summary.
        Expect: None and an empty array mapping.
        Why: Existing field-only experiments should retain their report format.
        """
        self.assertEqual(
            summarize_physics({**SELECTION, "metrics": []}, []), (None, {})
        )

    def test_seed_reductions_separate_scalar_and_trajectory_variation(self):
        """This test aims to verify that physical seed summaries use two distinct populations.

        Test ID: PHYR04
        Given: Two seeds with trajectory errors [[1,1],[1,3]] and [[5,3],[7,9]].
        When: Aggregate their physical reports.
        Expect: Curve mean [3.5,4], trajectory SD [.5,2], seed SD [2.5,2].
        Why: Pooling seed/trajectory samples would misstate both uncertainty measures.
        """
        first, a = summarize_physics(SELECTION, records())
        second, b = summarize_physics(SELECTION, records(((5, 3), (7, 9)), offset=4))
        summary, arrays = aggregate_physics([first, second], [a, b])
        metric = summary["metrics"]["momentum_x"]
        np.testing.assert_array_equal(metric["error_mean"], [3.5, 4])
        np.testing.assert_array_equal(metric["error_std"], [0.5, 2])
        np.testing.assert_array_equal(metric["error_seed_std"], [2.5, 2])
        self.assertEqual(metric["final_error_mean"], 4)
        self.assertEqual(metric["final_error_std"], 2)
        self.assertEqual(metric["rollout_error_mean"], 3.75)
        self.assertEqual(metric["rollout_error_std"], 2.25)
        np.testing.assert_array_equal(arrays["momentum_x"][2], [[3, 2], [4, 6]])

    def test_rejects_changed_selection(self):
        """This test aims to verify that physical seed aggregation requires an exact selection.

        Test ID: PHYR05
        Given: Matching observations with different declared physical options.
        When: Aggregate those seed reports.
        Expect: A ValueError identifies physical metric selection differences.
        Why: Different physical conventions cannot become training repetitions.
        """
        first, arrays = summarize_physics(SELECTION, records())
        second = deepcopy(first)
        second["selection"]["options"]["gamma"] = 1.4
        with self.assertRaisesRegex(ValueError, "selection differs"):
            aggregate_physics([first, second], [arrays, arrays])

    def test_rejects_changed_descriptors(self):
        """This test aims to verify that units remain identical between physical seed reports.

        Test ID: PHYR06
        Given: A second seed labels momentum error in different units.
        When: Aggregate otherwise equal physical reports.
        Expect: A ValueError names the differing metric descriptors.
        Why: Equally shaped curves do not establish compatible physical units.
        """
        first, arrays = summarize_physics(SELECTION, records())
        second = deepcopy(first)
        second["metrics"]["momentum_x"]["error_unit"] = "dimensionless"
        with self.assertRaisesRegex(ValueError, "descriptors differ"):
            aggregate_physics([first, second], [arrays, arrays])

    def test_rejects_changed_references(self):
        """This test aims to verify that repeated physical reports preserve each reference curve.

        Test ID: PHYR07
        Given: Two valid summaries whose first trajectory reference differs.
        When: Aggregate those physical reports.
        Expect: A ValueError names differing references.
        Why: Training seeds may change predictions but never official test fields.
        """
        first, a = summarize_physics(SELECTION, records())
        supplied = records()
        supplied[0]["momentum_x"]["reference"][0] += 1
        second, b = summarize_physics(SELECTION, supplied)
        with self.assertRaisesRegex(ValueError, "references differ"):
            aggregate_physics([first, second], [a, b])

    def test_rejects_invalid_error_values(self):
        """This test aims to verify that physical errors must be finite and nonnegative.

        Test ID: PHYR08
        Given: One trajectory error contains a negative value, NaN or infinity.
        When: Summarize its physical metric.
        Expect: A ValueError before a summary is returned.
        Why: Invalid norm values must never enter aggregate scientific results.
        """
        for value in (-1, np.nan, np.inf):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "finite curves and nonnegative"
                ):
                    summarize_physics(SELECTION, records(((value, 1), (1, 3))))

    def test_rejects_summary_array_disagreement(self):
        """This test aims to verify that physical summary curves agree with saved arrays.

        Test ID: PHYR09
        Given: A valid summary whose reported error mean is changed afterward.
        When: Validate the report against its original per-trajectory arrays.
        Expect: A ValueError names error_mean disagreement.
        Why: Stale scalar JSON cannot silently override numerical trajectory errors.
        """
        summary, arrays = summarize_physics(SELECTION, records())
        summary["metrics"]["momentum_x"]["error_mean"][0] += 1
        with self.assertRaisesRegex(ValueError, "error_mean does not match"):
            validate_physics(summary, arrays)

    def test_saved_npz_contains_only_numeric_arrays(self):
        """This test aims to verify that physical array files load without pickle permission.

        Test ID: PHYR10
        Given: Signed observable and nonnegative error arrays.
        When: Save and reopen physical_metrics.npz with allow_pickle=False.
        Expect: Exactly the metric's float64 (3,2,2) array with unchanged bytes.
        Why: Portable numeric reports must not require object deserialization.
        """
        _, arrays = summarize_physics(SELECTION, records())
        with tempfile.TemporaryDirectory() as temporary:
            path = write_physics_arrays(Path(temporary), arrays)
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(archive.files, ["momentum_x"])
                np.testing.assert_array_equal(
                    archive["momentum_x"], arrays["momentum_x"]
                )
                self.assertEqual(archive["momentum_x"].dtype, np.float64)

    def test_rejects_nonfinite_signed_observables(self):
        """This test aims to verify that signed physical observables remain finite.

        Test ID: PHYR17
        Given: Prediction or reference momentum contains NaN or infinity.
        When: Summarize that trajectory's physical curves.
        Expect: A ValueError identifying nonfinite curves.
        Why: Allowing negative observables must not permit invalid numerical values.
        """
        for kind in ("prediction", "reference"):
            for value in (np.nan, np.inf):
                with self.subTest(kind=kind, value=value):
                    supplied = records()
                    supplied[0]["momentum_x"][kind][0] = value
                    with self.assertRaisesRegex(ValueError, "finite curves"):
                        summarize_physics(SELECTION, supplied)

    def test_rejects_non_float64_saved_arrays(self):
        """This test aims to verify that persisted physical arrays retain float64 precision.

        Test ID: PHYR18
        Given: A valid summary paired with downcast float32 trajectory arrays.
        When: Validate the saved physical report.
        Expect: A ValueError requiring float64 arrays.
        Why: Report validation must enforce the declared numerical storage contract.
        """
        summary, arrays = summarize_physics(SELECTION, records())
        with self.assertRaisesRegex(ValueError, "float64"):
            validate_physics(
                summary,
                {name: values.astype(np.float32) for name, values in arrays.items()},
            )

    def test_rejects_incomplete_record_metric_set(self):
        """This test aims to verify that every trajectory supplies every selected observable.

        Test ID: PHYR19
        Given: The second trajectory omits the momentum metric from the first.
        When: Summarize physical trajectory records.
        Expect: A ValueError identifies trajectory one's differing metric names.
        Why: Missing physical diagnostics must not silently reduce the test population.
        """
        supplied = records()
        supplied[1] = {}
        with self.assertRaisesRegex(ValueError, "names differ for trajectory 1"):
            summarize_physics(SELECTION, supplied)

    def test_rejects_truncated_forecast_axis(self):
        """This test aims to verify that physical arrays retain the full declared horizon.

        Test ID: PHYR20
        Given: A valid two-step physical report and a declared three-step forecast.
        When: Validate the saved report against that forecast length.
        Expect: A ValueError requiring three forecast steps.
        Why: Physical curves cannot silently exclude a difficult final rollout step.
        """
        summary, arrays = summarize_physics(SELECTION, records())
        with self.assertRaisesRegex(ValueError, "3 forecast steps"):
            validate_physics(summary, arrays, steps=3)

    def test_observable_and_error_plots_have_separate_units(self):
        """This test aims to verify that physical plots separate signed observables and errors.

        Test ID: PHYR11
        Given: Signed momentum predictions with physical-unit absolute errors.
        When: Render a comparison using a capturing figure saver.
        Expect: Reference and model curves share the first axis and errors use the second.
        Why: Observable disagreement and field prediction error need distinct readable axes.
        """
        summary, _ = summarize_physics(SELECTION, records())
        figures = []
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "report"
            with patch(
                "operatorbench.inference.physical_reports.save_figure",
                side_effect=lambda figure, path: figures.append((figure, path)),
            ):
                physical_comparison_plots({"FNO": summary}, output, 2)
            try:
                figure, path = figures[0]
                self.assertEqual(path, output / "physics/momentum_x.png")
                curves = {line.get_label(): line for line in figure.axes[0].lines}
                np.testing.assert_array_equal(curves["Reference"].get_ydata(), [0, 1])
                np.testing.assert_array_equal(curves["FNO"].get_ydata(), [1, 2])
                self.assertIn(
                    "kg m s^-1", figure.axes[0].get_ylabel().replace("\n", " ")
                )
                self.assertIn(
                    "kg m s^-1", figure.axes[1].get_ylabel().replace("\n", " ")
                )
                self.assertEqual(figure.axes[1].lines[0].get_label(), "FNO")
            finally:
                for figure, _ in figures:
                    plt.close(figure)

    def test_long_physical_labels_fit_inside_figure(self):
        """This test aims to verify that physical plot labels remain visible for long diagnostic names.

        Test ID: PHYR31
        Given: A stored-frame mass-balance diagnostic with long observable and error units.
        When: Lay out its physical comparison figure.
        Expect: Both vertical labels and subplot titles remain inside the rendered canvas.
        Why: Scientific labels and units must remain readable in exported comparisons.
        """
        summary, _ = summarize_physics(SELECTION, records())
        metric = summary["metrics"]["momentum_x"]
        metric["label"] = "Approximate stored-frame mass-balance residual"
        metric["unit"] = "native density × area"
        metric["error_label"] = (
            "Absolute approximate stored-frame mass-balance residual error"
        )
        metric["error_unit"] = "native density × area"
        figures = []
        with tempfile.TemporaryDirectory() as temporary:
            with patch(
                "operatorbench.inference.physical_reports.save_figure",
                side_effect=lambda figure, path: figures.append(figure),
            ):
                physical_comparison_plots(
                    {"FNO": summary}, Path(temporary), 2, seeds=[17, 29]
                )
            try:
                figure = figures[0]
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()
                for axis in figure.axes:
                    for text in (axis.yaxis.label, axis.title):
                        bounds = text.get_window_extent(renderer)
                        self.assertGreaterEqual(bounds.x0, figure.bbox.x0)
                        self.assertGreaterEqual(bounds.y0, figure.bbox.y0)
                        self.assertLessEqual(bounds.x1, figure.bbox.x1)
                        self.assertLessEqual(bounds.y1, figure.bbox.y1)
            finally:
                for figure in figures:
                    plt.close(figure)

    def test_aggregate_table_keeps_many_long_physical_rows_visible(self):
        """This test aims to verify that aggregate physical tables preserve every row and title.

        Test ID: PHYR32
        Given: Three models with ordinary field errors and the default flow diagnostic rows.
        When: Lay out the table with long mass-balance labels and native physical units.
        Expect: Every cell and text lies inside the figure, with no table/title overlap.
        Why: Seed comparisons must retain readable metrics when physical diagnostics add many rows.
        """
        descriptors = {
            "mass": ("Mass", "native density × area"),
            "mass_balance": (
                "Approximate stored-frame mass-balance residual",
                "native density × area",
            ),
            "momentum_x": ("Momentum x", "native density × velocity × area"),
            "momentum_y": ("Momentum y", "native density × velocity × area"),
            "kinetic_energy": ("Kinetic energy", "native density × velocity² × area"),
            "enstrophy": ("Enstrophy", "native vorticity² × area"),
            "vorticity": ("Vorticity RMS", "native vorticity"),
            "density_nonpositive_fraction": ("Nonpositive density area fraction", "1"),
            "pressure_nonpositive_fraction": (
                "Nonpositive pressure area fraction",
                "1",
            ),
        }
        physical = {
            "metrics": {
                name: {
                    "label": label,
                    "unit": unit,
                    "error_label": "Absolute observable error",
                    "error_unit": unit,
                }
                for name, (label, unit) in descriptors.items()
            }
        }
        ordinary = (
            "full_relative_l2",
            "one_step_relative_l2",
            "final_step_relative_l2",
            "l1",
            "l2",
            "mean_square",
            "reference_mean_square",
            "peak_ratio",
        )
        metrics = {name: {"mean": 1.2345, "seed_std": 0.0432} for name in ordinary}
        for name in descriptors:
            for reduction in ("final", "rollout"):
                metrics[f"physical_{name}_{reduction}_error"] = {
                    "mean": 2.3456,
                    "seed_std": 0.0543,
                }
        models = {
            label: {"metrics": metrics, "physical_metrics": physical}
            for label in ("FNO", "SNO", "LSNO")
        }
        figure = _metric_table(models, "turbulent_radiative_layer_2D", [17, 29, 43])
        try:
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            axis = figure.axes[0]
            table = axis.tables[0]
            self.assertEqual(len(table.get_celld()), 108)
            texts = [axis.title]
            bounds = [table.get_window_extent(renderer)]
            for cell in table.get_celld().values():
                bounds.append(cell.get_window_extent(renderer))
                texts.append(cell.get_text())
            bounds.extend(text.get_window_extent(renderer) for text in texts)
            for extent in bounds:
                self.assertGreaterEqual(extent.x0, figure.bbox.x0)
                self.assertGreaterEqual(extent.y0, figure.bbox.y0)
                self.assertLessEqual(extent.x1, figure.bbox.x1)
                self.assertLessEqual(extent.y1, figure.bbox.y1)
            self.assertLess(
                table.get_window_extent(renderer).y1,
                axis.title.get_window_extent(renderer).y0,
            )
        finally:
            plt.close(figure)


class PhysicalSeedPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="physical-seeds-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.reports = report_fixture(self.root)
        attach_physics(self.reports)
        self.output = self.root / "aggregate"

    def test_aggregate_includes_physical_seed_metrics_and_arrays(self):
        """This test aims to verify that seed reports publish physical metrics with field errors.

        Test ID: PHYR12
        Given: Two seeds and three models with known amplitude errors and fixed references.
        When: Publish aggregate seed reports.
        Expect: Final-error mean eight, seed SD two, physical NPZ files and comparison PNG.
        Why: Physical diagnostics must receive the same repeated-run treatment as field norms.
        """
        aggregate_seed_reports(self.reports, self.output)
        report = json.loads((self.output / "metrics.json").read_text())
        metric = report["models"]["FNO"]["metrics"]["physical_amplitude_final_error"]
        self.assertEqual(metric, {"mean": 8, "seed_std": 2})
        self.assertTrue((self.output / "physics/amplitude.png").is_file())
        with np.load(
            self.output / "fno-physical_metrics.npz", allow_pickle=False
        ) as archive:
            np.testing.assert_array_equal(
                archive["amplitude"][2], [[3, 4, 5], [5, 8, 11]]
            )
        with (self.output / "metrics.csv").open(newline="") as file:
            metrics = {row["metric"]: row for row in csv.DictReader(file)}
        self.assertIn("physical_amplitude_final_error", metrics)
        self.assertIn("physical_amplitude_rollout_error", metrics)
        self.assertEqual(
            metrics["physical_amplitude_final_error"]["unit"], "native pressure"
        )

    def test_rejects_missing_physical_report_for_one_model(self):
        """This test aims to verify that model comparisons cannot mix selected and absent physics.

        Test ID: PHYR13
        Given: LSNO omits the physical summary retained by FNO and SNO.
        When: Aggregate the otherwise completed repeated experiments.
        Expect: A ValueError before creating aggregate output.
        Why: Physical comparisons must include the same observables for every model and seed.
        """
        path = self.reports[17] / "metrics.json"
        report = json.loads(path.read_text())
        model = report["models"]["LSNO"]
        del model["physical_metrics"]
        directory = Path(model["run_directory"]) / "evaluation"
        value = json.loads((directory / "metrics.json").read_text())
        del value["physical_metrics"]
        write_json(directory / "metrics.json", value)
        write_json(path, report)
        with self.assertRaisesRegex(ValueError, "selection differs"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_wrong_physical_trajectory_count(self):
        """This test aims to verify that physical arrays cover the exact saved test population.

        Test ID: PHYR14
        Given: A model's physical NPZ omits one of its two test trajectories.
        When: Aggregate seed reports.
        Expect: A ValueError requiring two ordered test trajectories.
        Why: Valid curve dimensions alone cannot permit dropping an official test member.
        """
        report = json.loads((self.reports[17] / "metrics.json").read_text())
        path = (
            Path(report["models"]["FNO"]["run_directory"])
            / "evaluation/physical_metrics.npz"
        )
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name][:, :1] for name in archive.files}
        np.savez(path, **arrays)
        with self.assertRaisesRegex(ValueError, "2 ordered test trajectories"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_physical_output_symlink_into_input_report(self):
        """This test aims to verify that physical array output paths protect source reports.

        Test ID: PHYR15
        Given: The aggregate FNO NPZ path aliases an input model's physical array file.
        When: Aggregate all seed reports.
        Expect: A ValueError before replacing the aliased input bytes.
        Why: Newly added physical artifacts need the same input protection as scalar JSON.
        """
        report = json.loads((self.reports[17] / "metrics.json").read_text())
        source = (
            Path(report["models"]["FNO"]["run_directory"])
            / "evaluation/physical_metrics.npz"
        )
        before = source.read_bytes()
        self.output.mkdir()
        (self.output / "fno-physical_metrics.npz").symlink_to(source)
        with self.assertRaisesRegex(ValueError, "inside an input"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertEqual(source.read_bytes(), before)

    def test_rejects_physical_plot_symlink_into_raw_data(self):
        """This test aims to verify that physical PNG output paths protect native collections.

        Test ID: PHYR16
        Given: The aggregate physics folder aliases the native raw collection.
        When: Aggregate all seed reports.
        Expect: A ValueError before writing any physical PNG into that collection.
        Why: Report path safety must also cover newly introduced observable plots.
        """
        self.output.mkdir()
        (self.output / "physics").symlink_to(
            self.root / "raw", target_is_directory=True
        )
        with self.assertRaisesRegex(ValueError, "raw Well"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertFalse((self.root / "raw/amplitude.png").exists())

    def test_rejects_profile_for_different_source_dataset(self):
        """This test aims to verify that physical profiles describe the saved Well dataset.

        Test ID: PHYR21
        Given: A Helmholtz model and matching campaign/model summaries declaring a flow profile.
        When: Aggregate its completed seed reports.
        Expect: A ValueError identifies the profile/source dataset mismatch before publication.
        Why: Consistent numerical arrays cannot establish the correct scientific problem alone.
        """
        path = self.reports[17] / "metrics.json"
        report = json.loads(path.read_text())
        model = report["models"]["FNO"]
        model["physical_metrics"]["selection"][
            "dataset"
        ] = "turbulent_radiative_layer_2D"
        directory = Path(model["run_directory"]) / "evaluation"
        value = {key: item for key, item in model.items() if key != "run_directory"}
        write_json(directory / "metrics.json", value)
        write_json(path, report)
        with self.assertRaisesRegex(ValueError, "profile dataset differs"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_manifest_output_aliasing_input_report(self):
        """This test aims to verify that seed aggregation guards the physical ownership manifest path.

        Test ID: PHYR27
        Given: The aggregate physics manifest path aliases an input model's metrics JSON.
        When: Aggregate physical seed reports.
        Expect: A ValueError before either source bytes or aggregate metrics are written.
        Why: New manifest publication must protect authoritative reports just like NPZ outputs.
        """
        report = json.loads((self.reports[17] / "metrics.json").read_text())
        source = (
            Path(report["models"]["FNO"]["run_directory"]) / "evaluation/metrics.json"
        )
        before = source.read_bytes()
        (self.output / "physics").mkdir(parents=True)
        (self.output / "physics/manifest.json").symlink_to(source)
        with self.assertRaisesRegex(ValueError, "inside an input"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertEqual(source.read_bytes(), before)
        self.assertFalse((self.output / "metrics.json").exists())

    def test_disabled_aggregate_clears_owned_physical_artifacts(self):
        """This test aims to verify that disabling aggregated physics clears its owned arrays and figures.

        Test ID: PHYR29
        Given: A completed physical aggregate followed by field-only source summaries.
        When: Regenerate the aggregate from the same explicit seed reports.
        Expect: All three aggregate physical NPZs and owned amplitude PNG are removed.
        Why: A disabled scientific selection must not leave artifacts suggesting it was evaluated.
        """
        aggregate_seed_reports(self.reports, self.output)
        remove_physical_summaries(self.reports)
        aggregate_seed_reports(self.reports, self.output)
        for label in ("fno", "sno", "lsno"):
            self.assertFalse((self.output / f"{label}-physical_metrics.npz").exists())
        self.assertFalse((self.output / "physics/amplitude.png").exists())
        self.assertEqual(
            json.loads((self.output / "physics/manifest.json").read_text())["plots"], []
        )
        report = json.loads((self.output / "metrics.json").read_text())
        self.assertNotIn("physical_metrics", report["models"]["FNO"])

    def test_disabled_npz_cleanup_still_guards_input_aliases(self):
        """This test aims to verify that disabled aggregate NPZ cleanup retains path protection.

        Test ID: PHYR30
        Given: Field-only summaries and an aggregate NPZ path aliasing an old input physical file.
        When: Aggregate without physical diagnostics.
        Expect: A ValueError before deleting the symlink or changing linked source bytes.
        Why: Disabled-output cleanup must not bypass authoritative input protection.
        """
        report = json.loads((self.reports[17] / "metrics.json").read_text())
        source = (
            Path(report["models"]["FNO"]["run_directory"])
            / "evaluation/physical_metrics.npz"
        )
        before = source.read_bytes()
        remove_physical_summaries(self.reports)
        self.output.mkdir()
        alias = self.output / "fno-physical_metrics.npz"
        alias.symlink_to(source)
        with self.assertRaisesRegex(ValueError, "inside an input"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertTrue(alias.is_symlink())
        self.assertEqual(source.read_bytes(), before)


class PhysicalPlotOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="physical-plots-")
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)
        self.summary, _ = summarize_physics(SELECTION, records())

    def test_reselection_removes_only_obsolete_owned_pngs(self):
        """This test aims to verify that physical plot reruns retire obsolete owned observables.

        Test ID: PHYR22
        Given: A momentum plot owned by the renderer and an unrelated user PNG.
        When: Render a replacement metric selection.
        Expect: The momentum PNG disappears, the replacement exists, and the user PNG remains.
        Why: Changing a scientific profile must not leave misleading plots or erase unrelated work.
        """
        physical_comparison_plots({"FNO": self.summary}, self.output, 2)
        unrelated = self.output / "physics/user_plot.png"
        unrelated.write_bytes(b"user bytes")
        changed = deepcopy(self.summary)
        changed["selection"]["metrics"] = ["mass"]
        changed["metrics"] = {"mass": changed["metrics"]["momentum_x"]}
        physical_comparison_plots({"FNO": changed}, self.output, 2)
        self.assertFalse((self.output / "physics/momentum_x.png").exists())
        self.assertTrue((self.output / "physics/mass.png").is_file())
        self.assertEqual(unrelated.read_bytes(), b"user bytes")
        self.assertEqual(
            json.loads((self.output / "physics/manifest.json").read_text()),
            {"schema": 1, "plots": ["mass.png"]},
        )

    def test_disabled_physics_removes_owned_plots(self):
        """This test aims to verify that disabling physical diagnostics clears their owned figures.

        Test ID: PHYR23
        Given: A previous physical report containing one owned momentum PNG.
        When: Render an empty model selection.
        Expect: That PNG is removed and the manifest records no owned plots.
        Why: Disabled diagnostics must not retain visible outputs from an older selection.
        """
        physical_comparison_plots({"FNO": self.summary}, self.output, 2)
        self.assertEqual(physical_comparison_plots({}, self.output, 2), [])
        self.assertFalse((self.output / "physics/momentum_x.png").exists())
        self.assertEqual(
            json.loads((self.output / "physics/manifest.json").read_text())["plots"], []
        )

    def test_rejects_manifest_names_outside_owned_png_contract(self):
        """This test aims to verify that physical plot manifests cannot name arbitrary deletion paths.

        Test ID: PHYR24
        Given: A manifest naming traversal paths, nested paths or nonconforming extensions.
        When: Disable physical figures and request owned-file cleanup.
        Expect: Every malformed name raises before the outside sentinel changes.
        Why: Cleanup ownership must be confined to simple renderer-generated PNG filenames.
        """
        directory = self.output / "physics"
        directory.mkdir()
        sentinel = self.output / "outside.png"
        sentinel.write_bytes(b"preserved")
        for name in ("../outside.png", "nested/mass.png", "mass.svg", "Mass.png"):
            with self.subTest(name=name):
                write_json(directory / "manifest.json", {"schema": 1, "plots": [name]})
                with self.assertRaisesRegex(ValueError, "simple lower snake_case PNG"):
                    physical_comparison_plots({}, self.output, 2)
                self.assertEqual(sentinel.read_bytes(), b"preserved")

    def test_obsolete_owned_symlink_is_unlinked_without_changing_target(self):
        """This test aims to verify that obsolete owned PNG symlinks are removed without following them.

        Test ID: PHYR25
        Given: An owned momentum PNG path symlinks to an unrelated target file.
        When: Disable physical diagnostics.
        Expect: The symlink disappears and its target bytes remain unchanged.
        Why: Cleaning generated artifact paths must never delete the linked external content.
        """
        directory = self.output / "physics"
        directory.mkdir()
        target = self.output / "original.png"
        target.write_bytes(b"original")
        link = directory / "momentum_x.png"
        link.symlink_to(target)
        write_json(directory / "manifest.json", {"schema": 1, "plots": [link.name]})
        physical_comparison_plots({}, self.output, 2)
        self.assertFalse(link.is_symlink())
        self.assertEqual(target.read_bytes(), b"original")

    def test_rejects_symlinked_ownership_manifest(self):
        """This test aims to verify that physical cleanup refuses a symlinked ownership manifest.

        Test ID: PHYR26
        Given: physics/manifest.json aliases another report's JSON file.
        When: Request disabled-plot cleanup.
        Expect: A ValueError before the linked manifest changes.
        Why: Ownership instructions and publication must remain inside the intended report.
        """
        directory = self.output / "physics"
        directory.mkdir()
        target = self.output / "original.json"
        write_json(target, {"schema": 1, "plots": []})
        original = target.read_bytes()
        (directory / "manifest.json").symlink_to(target)
        with self.assertRaisesRegex(ValueError, "manifest must not be a symlink"):
            physical_comparison_plots({}, self.output, 2)
        self.assertEqual(target.read_bytes(), original)

    def test_rejects_malformed_ownership_manifest_schema(self):
        """This test aims to verify that physical plot ownership has one explicit JSON schema.

        Test ID: PHYR28
        Given: Missing fields, a boolean schema version or a string instead of plot names.
        When: Request disabled-plot cleanup.
        Expect: A ValueError before modifying the malformed manifest.
        Why: Ambiguous ownership declarations must not authorize artifact deletion.
        """
        directory = self.output / "physics"
        directory.mkdir()
        for value in (
            {"schema": 1},
            {"schema": True, "plots": []},
            {"schema": 1, "plots": "mass.png"},
        ):
            with self.subTest(value=value):
                path = directory / "manifest.json"
                write_json(path, value)
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "must contain schema 1"):
                    physical_comparison_plots({}, self.output, 2)
                self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
