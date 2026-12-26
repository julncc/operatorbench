"""Check saved-model rollout metrics and comparison figures."""

import json
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import matplotlib.pyplot as plt
import torch

from operatorbench.data.case_data import load_source_case
from operatorbench.experiments.comparisons import run_comparison
from operatorbench.inference import evaluation_metrics, saved_models
from operatorbench.inference import saved_comparison as comparison
from operatorbench.visualization import metric_plots
from test_comparison_runner import small_comparison
from test_case_data import generated_spec, well_spec, write_well


def saved_settings(case):
    """Describe the canonical selected case using its persisted declarations."""
    return {
        "run": {"case": case.name, "fold": case.fold},
        "data": {
            "cases": [
                {
                    "name": case.name,
                    "artifact_path": str(case.path),
                    "source": deepcopy(case.snapshot["source"]),
                    "task": deepcopy(case.snapshot["task"]),
                    "split": deepcopy(case.snapshot["split"]),
                    "folds": list(case.spec.folds),
                }
            ]
        },
    }


class ModelComparisonTests(unittest.TestCase):
    def test_repeated_model_labels_preserve_saved_run_order(self):
        """This test aims to verify that repeated model labels follow saved-run order.

        Test ID: MC22
        Given: Saved runs ordered FNO, SNO, FNO and FNO.
        When: Derive display labels and model occurrence indexes.
        Expect: FNO labels have suffixes 1, 2 and 3 while the unique SNO label has none.
        Why: Saved-test and independent comparisons must identify the same model consistently.
        """
        runs = [
            ({"model": {"model": name}}, Path(name), None)
            for name in ("fno", "sno", "fno", "fno")
        ]
        self.assertEqual(
            saved_models.model_labels(runs),
            [("FNO 1", 1), ("SNO", 1), ("FNO 2", 2), ("FNO 3", 3)],
        )

    def test_final_statistics_report_mean_square(self):
        """This test aims to verify that final statistics report the prediction mean square.

        Test ID: MC01
        Given: Two scalar frames with known predicted values.
        When: Calculate final-frame statistics.
        Expect: The mean square matches the hand calculation across all pixels.
        Why: The table must report a meaningful final-frame field statistic.
        """
        reference = np.array([[[[0.0], [2.0]]], [[[0.0], [10.0]]]])
        prediction = np.array([[[[0.0], [2.2]]], [[[0.0], [10.4]]]])
        stats = evaluation_metrics.final_statistics(prediction, reference)
        self.assertAlmostEqual(stats["mean_square"], (2.2**2 + 10.4**2) / 4)

    def test_final_statistics_average_each_peak_ratio(self):
        """This test aims to verify that peak ratios are averaged per trajectory.

        Test ID: MC08
        Given: Two scalar frames with different reference and predicted peaks.
        When: Calculate final-frame statistics.
        Expect: The peak ratio is the mean of the two individual ratios.
        Why: Each trajectory must contribute equally despite its field scale.
        """
        reference = np.array([[[[0.0], [2.0]]], [[[0.0], [10.0]]]])
        prediction = np.array([[[[0.0], [2.2]]], [[[0.0], [10.4]]]])
        stats = evaluation_metrics.final_statistics(prediction, reference)
        self.assertAlmostEqual(stats["peak_ratio"], (1.1 + 1.04) / 2)

    def test_mean_square_standard_deviation_uses_trajectory_values(self):
        """This test aims to verify that mean-square SD is computed across trajectories.

        Test ID: MC11
        Given: Two final predictions with per-trajectory mean squares 2 and 8.
        When: Calculate final-frame statistics.
        Expect: The population standard deviation of the mean squares is 3.
        Why: SD must describe variability between trajectories rather than pixels.
        """
        reference = np.array([[[[1.0], [1.0]]], [[[1.0], [1.0]]]])
        prediction = np.array([[[[0.0], [2.0]]], [[[0.0], [4.0]]]])
        stats = evaluation_metrics.final_statistics(prediction, reference)
        self.assertAlmostEqual(stats["mean_square_std"], 3.0)

    def test_peak_ratio_standard_deviation_uses_trajectory_values(self):
        """This test aims to verify that peak-ratio SD is computed across trajectories.

        Test ID: MC12
        Given: Two final fields with predicted-to-reference peak ratios 1 and 2.
        When: Calculate final-frame statistics.
        Expect: The population standard deviation of the ratios is 0.5.
        Why: The table must report variation of the same quantity it averages.
        """
        reference = np.array([[[[1.0]]], [[[2.0]]]])
        prediction = np.array([[[[1.0]]], [[[4.0]]]])
        stats = evaluation_metrics.final_statistics(prediction, reference)
        self.assertAlmostEqual(stats["peak_ratio_std"], 0.5)

    def test_peak_ratio_accepts_exact_multichannel_prediction_with_zero_channel(self):
        """This test aims to verify that an exact multichannel prediction has peak ratio one.

        Test ID: MC23
        Given: An exact prediction of a reference frame with channel values 1 and 0.
        When: Calculate final-frame statistics with invalid division treated as an error.
        Expect: Peak ratio is 1 with population SD 0 and mean square 0.5.
        Why: A zero reference channel must not prevent evaluating a valid multichannel frame.
        """
        reference = np.array([[[[1.0, 0.0]]]])
        with np.errstate(divide="raise", invalid="raise"):
            stats = evaluation_metrics.final_statistics(reference, reference)
        self.assertEqual(stats["peak_ratio"], 1.0)
        self.assertEqual(stats["peak_ratio_std"], 0.0)
        self.assertEqual(stats["mean_square"], 0.5)

    def test_zero_reference_channel_is_excluded_only_from_peak_ratio(self):
        """This test aims to verify that zero reference channels are excluded only from peak ratios.

        Test ID: MC24
        Given: Reference channels 2 and 0, with predictions 0 and either 0 or 100.
        When: Calculate final-frame statistics for both predictions.
        Expect: Both peak ratios are 0 while mean squares are respectively 0 and 5000.
        Why: Reference values determine peak eligibility; prediction values in an excluded
        channel must still contribute to other field statistics.
        """
        reference = np.array([[[[2.0, 0.0]]]])
        for zero_channel_prediction, expected_square in ((0.0, 0.0), (100.0, 5000.0)):
            with self.subTest(zero_channel_prediction=zero_channel_prediction):
                prediction = np.array([[[[0.0, zero_channel_prediction]]]])
                stats = evaluation_metrics.final_statistics(prediction, reference)
                self.assertEqual(stats["peak_ratio"], 0.0)
                self.assertEqual(stats["mean_square"], expected_square)

    def test_peak_ratio_weights_trajectories_equally_with_different_eligible_channels(
        self,
    ):
        """This test aims to verify that peak ratios equally weight trajectories with different channel counts.

        Test ID: MC25
        Given: One trajectory with eligible channel ratio 2 and another with ratios 3 and 4.
        When: Calculate final-frame statistics with a zero reference channel in the first trajectory.
        Expect: The trajectory ratios 2 and 3.5 yield mean 2.75 and population SD 0.75.
        Why: Pooling eligible channels would give trajectories unequal weight and change both statistics.
        """
        reference = np.array([[[[1.0, 0.0]]], [[[1.0, 2.0]]]])
        prediction = np.array([[[[2.0, 100.0]]], [[[3.0, 8.0]]]])
        stats = evaluation_metrics.final_statistics(prediction, reference)
        self.assertEqual(stats["peak_ratio"], 2.75)
        self.assertEqual(stats["peak_ratio_std"], 0.75)

    def test_comparison_figure_has_no_overshoot(self):
        """This test aims to verify that the comparison figure omits overshoot.

        Test ID: MC07
        Given: Two models with relative errors, mean squares and peak ratios.
        When: Plot their forecast comparison.
        Expect: Both models and the remaining metrics appear without overshoot text.
        Why: The figure should contain only the requested comparison metrics.
        """
        case = SimpleNamespace(
            name="wave_anisotropic", fold=0, times=np.arange(4) * 0.05
        )
        stats = {
            "errors": np.array([0.1, 0.2]),
            "error_std": np.array([0.02, 0.04]),
            "mean_square": 0.5,
            "mean_square_std": 0.1,
            "reference_mean_square": 0.7,
            "reference_mean_square_std": 0.2,
            "peak_ratio": 0.9,
            "peak_ratio_std": 0.05,
        }
        figure = metric_plots.metric_comparison_figure(
            case, {"FNO": stats, "LSNO": stats}, 2, 2, vorticity=False
        )
        self.addCleanup(plt.close, figure)
        labels = [text.get_text() for text in figure.texts]
        for axis in figure.axes:
            labels.extend(text.get_text() for text in axis.texts)
        self.assertFalse(any("overshoot" in label.lower() for label in labels))
        self.assertIn("Mean squared field", labels)
        self.assertIn("Peak / reference peak", labels)
        labels = [line.get_label() for line in figure.axes[0].lines]
        self.assertIn("FNO", labels)
        self.assertIn("LSNO", labels)

    def test_comparison_table_shows_standard_deviations(self):
        """This test aims to verify that the table displays across-trajectory standard deviations.

        Test ID: MC09
        Given: Two steps and known field and peak statistics with standard deviations.
        When: Plot one model's forecast comparison.
        Expect: Each metric and the reference show their mean and standard deviation;
        mean squares use scientific notation.
        Why: The table must show trajectory variability for every reported statistic.
        """
        case = SimpleNamespace(name="wave", fold=0, times=np.arange(4) * 0.05)
        stats = {
            "errors": np.array([0.1, 0.2]),
            "error_std": np.array([0.02, 0.04]),
            "mean_square": 0.5,
            "mean_square_std": 0.1,
            "reference_mean_square": 0.7,
            "reference_mean_square_std": 0.2,
            "peak_ratio": 0.9,
            "peak_ratio_std": 0.05,
        }
        figure = metric_plots.metric_comparison_figure(
            case, {"FNO": stats}, 2, 2, vorticity=False
        )
        self.addCleanup(plt.close, figure)
        labels = [text.get_text() for text in figure.axes[1].texts]
        for expected in (
            "10.00 ± 2.00%",
            "20.00 ± 4.00%",
            "5.000e-01\n± 1.00e-01",
            "0.900 ± 0.050",
        ):
            self.assertIn(expected, labels)
        self.assertIn(
            "Final frame · reference mean square: 7.000e-01 ± 2.00e-01", labels
        )

    def test_comparison_curve_shows_standard_deviation(self):
        """This test aims to verify that rollout error bars display standard deviations.

        Test ID: MC10
        Given: A first-step mean relative error of 10% with standard deviation 2%.
        When: Plot the forecast comparison.
        Expect: Its first error bar spans 8% to 12%.
        Why: The whiskers must correspond to across-trajectory variability.
        """
        case = SimpleNamespace(name="wave", fold=0, times=np.arange(4) * 0.05)
        stats = {
            "errors": np.array([0.1, 0.2]),
            "error_std": np.array([0.02, 0.04]),
            "mean_square": 0.5,
            "mean_square_std": 0.1,
            "reference_mean_square": 0.7,
            "reference_mean_square_std": 0.2,
            "peak_ratio": 0.9,
            "peak_ratio_std": 0.05,
        }
        figure = metric_plots.metric_comparison_figure(
            case, {"FNO": stats}, 2, 2, vorticity=False
        )
        self.addCleanup(plt.close, figure)
        errorbar = figure.axes[0].containers[0]
        segment = errorbar.lines[2][0].get_segments()[0]
        np.testing.assert_allclose(segment, [[1, 8], [1, 12]])

    def test_curve_markers_align_with_error_bars(self):
        """This test aims to verify that every curve marker aligns with its error bar.

        Test ID: MC17
        Given: A 40-step forecast with different means and standard deviations per step.
        When: Plot its rollout curve and error bars.
        Expect: The markers and error bars share the same forecast steps and mean values.
        Why: Error bars must be visibly attached to the points they describe.
        """
        steps = 40
        case = SimpleNamespace(name="wave", fold=0, times=np.arange(steps + 1) * 0.05)
        stats = {
            "errors": np.linspace(0.2, 0.6, steps),
            "error_std": np.full(steps, 0.05),
            "mean_square": 0.5,
            "mean_square_std": 0.1,
            "reference_mean_square": 0.7,
            "reference_mean_square_std": 0.2,
            "peak_ratio": 0.9,
            "peak_ratio_std": 0.05,
        }
        figure = metric_plots.metric_comparison_figure(
            case, {"FNO": stats}, 2, steps, vorticity=False
        )
        self.addCleanup(plt.close, figure)
        axis = figure.axes[0]
        line = axis.lines[0]
        indexes = line.get_markevery()
        markers_x = np.asarray(line.get_xdata())[indexes]
        markers_y = np.asarray(line.get_ydata())[indexes]
        segments = np.array(axis.containers[0].lines[2][0].get_segments())
        np.testing.assert_allclose(segments[:, 0, 0], markers_x)
        np.testing.assert_allclose(segments[:, :, 1].mean(axis=1), markers_y)
        self.assertEqual(markers_x[-1], steps)

    def test_comparison_curve_clips_lower_error_bar_at_zero(self):
        """This test aims to verify that the lower error bar stops at zero.

        Test ID: MC15
        Given: A first-step mean relative error of 1% with standard deviation 3%.
        When: Plot the forecast comparison.
        Expect: Its first error bar spans 0% to 4%.
        Why: Relative errors cannot be negative and the plot labels this truncation.
        """
        case = SimpleNamespace(name="wave", fold=0, times=np.arange(3) * 0.05)
        stats = {
            "errors": np.array([0.01]),
            "error_std": np.array([0.03]),
            "mean_square": 0.5,
            "mean_square_std": 0.1,
            "reference_mean_square": 0.7,
            "reference_mean_square_std": 0.2,
            "peak_ratio": 0.9,
            "peak_ratio_std": 0.05,
        }
        figure = metric_plots.metric_comparison_figure(
            case, {"FNO": stats}, 2, 1, vorticity=False
        )
        self.addCleanup(plt.close, figure)
        segment = figure.axes[0].containers[0].lines[2][0].get_segments()[0]
        np.testing.assert_allclose(segment, [[1, 0], [1, 4]])

    def test_vorticity_table_scales_enstrophy_standard_deviation(self):
        """This test aims to verify that enstrophy SD uses half the squared-field SD.

        Test ID: MC16
        Given: Mean squared vorticity 0.5 ± 0.1 and reference 0.7 ± 0.2.
        When: Plot a vorticity comparison.
        Expect: Enstrophy is 0.25 ± 0.05 and the reference is 0.35 ± 0.1.
        Why: Both the mean and SD must reflect the one-half enstrophy convention.
        """
        case = SimpleNamespace(name="turbulence", fold=0, times=np.arange(3) * 0.05)
        stats = {
            "errors": np.array([0.1]),
            "error_std": np.array([0.02]),
            "mean_square": 0.5,
            "mean_square_std": 0.1,
            "reference_mean_square": 0.7,
            "reference_mean_square_std": 0.2,
            "peak_ratio": 0.9,
            "peak_ratio_std": 0.05,
        }
        figure = metric_plots.metric_comparison_figure(
            case, {"FNO": stats}, 2, 1, vorticity=True
        )
        self.addCleanup(plt.close, figure)
        labels = [text.get_text() for text in figure.axes[1].texts]
        self.assertIn("2.500e-01\n± 5.00e-02", labels)
        self.assertIn("Final frame · reference enstrophy: 3.500e-01 ± 1.00e-01", labels)

    def test_peak_ratio_rejects_zero_reference(self):
        """This test aims to verify that final statistics reject an undefined peak ratio.

        Test ID: MC02
        Given: A final reference frame whose values are all zero.
        When: Calculate final-frame statistics.
        Expect: A ValueError identifies the undefined peak ratio.
        Why: Division by a zero reference peak must not produce a misleading number.
        """
        reference = np.zeros((1, 2, 2, 1))
        with self.assertRaisesRegex(ValueError, "peak ratio"):
            evaluation_metrics.final_statistics(reference, reference)

    def test_different_history_lengths_are_rejected(self):
        """This test aims to verify that comparisons reject different history lengths.

        Test ID: MC03
        Given: Two runs with the same case and split but different history lengths.
        When: Compare the selected runs.
        Expect: A ValueError identifies different saved forecasting tasks.
        Why: Models must be assessed with the same forecast origin and test data.
        """
        with tempfile.TemporaryDirectory() as temporary:
            problem = Path(temporary)
            case = load_source_case(generated_spec(problem), 0)
            first, second = saved_settings(case), saved_settings(case)
            second["data"]["cases"][0]["task"]["history"] = 2
            changed = deepcopy(case.snapshot)
            changed["task"]["history"] = 2
            runs = []
            for name, settings, snapshot in (
                ("first", first, case.snapshot),
                ("second", second, changed),
            ):
                directory = problem / name
                directory.mkdir()
                (directory / "data.json").write_text(json.dumps(snapshot))
                runs.append((settings, directory, directory / "best.ckpt"))
            with (
                patch.object(comparison, "saved_runs", return_value=runs),
                patch.object(comparison, "load_saved_test_case", return_value=case),
                self.assertRaisesRegex(ValueError, "same saved source, task"),
            ):
                comparison.compare(problem, 0)

    def test_no_saved_models_reports_fold(self):
        """This test aims to verify that comparison discovery reports an empty fold.

        Test ID: MC04
        Given: A problem directory with an empty runs folder.
        When: Search for saved runs in fold 2.
        Expect: A ValueError identifies the fold and runs directory.
        Why: A missing model must not result in a blank comparison figure.
        """
        with tempfile.TemporaryDirectory() as temporary:
            problem = Path(temporary)
            (problem / "runs").mkdir()
            with self.assertRaisesRegex(ValueError, "fold 2"):
                saved_models.saved_runs(problem, 2)

    def evaluation_stats(self):
        """Evaluate two small trajectories with known forecast errors."""
        predictions = [
            np.array([[[[3.0]]], [[[8.0]]]], dtype=np.float32),
            np.array([[[[4.0]]], [[[12.0]]]], dtype=np.float32),
        ]
        trajectories = [
            torch.tensor([1, 2, 4], dtype=torch.float32).reshape(3, 1, 1, 1),
            torch.tensor([1, 4, 8], dtype=torch.float32).reshape(3, 1, 1, 1),
        ]
        case = SimpleNamespace(
            history=1, trajectory=lambda role, index: (trajectories[index], None)
        )
        with (
            patch.object(comparison, "build_model", return_value=object()),
            patch.object(
                comparison, "restore_prediction_model", return_value=(object(), None)
            ),
            patch.object(comparison, "predict_trajectory", side_effect=predictions),
        ):
            stats = comparison._evaluate_model(
                {"run": {}, "model": {}, "training": {}},
                Path("run"),
                Path("best.ckpt"),
                case,
                2,
                2,
                "cpu",
            )
        return stats

    def test_evaluation_averages_each_trajectorys_relative_error(self):
        """This test aims to verify that evaluation averages relative errors per trajectory.

        Test ID: MC06
        Given: Two test trajectories with different amplitudes and relative errors.
        When: Evaluate two forecast steps with deterministic model predictions.
        Expect: Mean relative L2 is 25% at step one and 75% at step two.
        Why: Each trajectory must contribute equally regardless of its field amplitude.
        """
        np.testing.assert_allclose(self.evaluation_stats()["errors"], [0.25, 0.75])

    def test_evaluation_reports_error_standard_deviation(self):
        """This test aims to verify that evaluation reports relative-error SD per step.

        Test ID: MC13
        Given: Two trajectories with errors 50% and 0%, then 100% and 50%.
        When: Evaluate their forecast steps.
        Expect: Population standard deviation is 25% at both steps.
        Why: The curve's error bars must reflect variability between trajectories.
        """
        np.testing.assert_allclose(self.evaluation_stats()["error_std"], [0.25, 0.25])

    def test_evaluation_reports_reference_mean_square_standard_deviation(self):
        """This test aims to verify that evaluation reports reference mean-square SD.

        Test ID: MC14
        Given: Two final reference frames with scalar values 4 and 8.
        When: Evaluate the two forecasts.
        Expect: Reference mean square is 40 with population standard deviation 24.
        Why: The reference table value should include its variation across trajectories.
        """
        stats = self.evaluation_stats()
        self.assertAlmostEqual(stats["reference_mean_square"], 40)
        self.assertAlmostEqual(stats["reference_mean_square_std"], 24)

    def test_saved_models_create_comparison_figure(self):
        """This test aims to verify that comparison evaluates saved models on their test fold.

        Test ID: MC05
        Given: A moved problem folder with normalized FNO and LSNO runs.
        When: Compare their best checkpoints after removing run metadata and scale files.
        Expect: Both models are plotted in a PNG in the problem's comparison directory.
        Why: Saved data, checkpoint restoration, scaling and rendering must work together.
        """
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings = small_comparison(root)
            settings["models"] = {
                name: settings["models"][name] for name in ("lsno", "fno")
            }
            path = root / "config.json"
            path.write_text(json.dumps(settings))
            run_comparison(
                path, 0, source_revisions={"datum": "test", "operatorbench": "test"}
            )
            original = root / "campaign" / "diffusion"
            problem = root / "moved-problem"
            shutil.move(original, problem)
            for directory in (problem / "runs").iterdir():
                (directory / "run.json").unlink()
                (directory / "normalization.json").unlink()
            with patch.object(
                comparison,
                "metric_comparison_figure",
                wraps=metric_plots.metric_comparison_figure,
            ) as plot:
                output = comparison.compare(problem, 0, device="cpu", steps=1, count=1)
            self.assertEqual(output, problem / "comparisons" / "fold-0-metrics.png")
            self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(set(plot.call_args.args[1]), {"LSNO", "FNO"})

    def test_well_saved_test_data_preserves_official_membership(self):
        """This test aims to verify that saved-model comparison loads official Well membership.

        Test ID: MC18
        Given: A saved Well snapshot and separate native HDF5 files for all roles.
        When: Restore test data through the comparison loader.
        Expect: The source case stays lazy and returns native test values 200 through 217.
        Why: Comparison must use authoritative external identities without generated CSV files.
        """
        with tempfile.TemporaryDirectory() as temporary:
            spec = well_spec(Path(temporary))
            for native, offset in (("train", 0), ("valid", 100), ("test", 200)):
                write_well(spec.source.data_path / "data" / native / "tiny.h5", offset)
            initial = load_source_case(spec, 0)
            directory = spec.artifact_path / "runs" / "fixture"
            directory.mkdir(parents=True)
            (directory / "data.json").write_text(json.dumps(initial.snapshot))
            case = saved_models.load_saved_test_case(
                spec.artifact_path, 0, saved_settings(initial), directory
            )
            self.assertIsNone(case.eager)
            self.assertEqual(case.membership, initial.membership)
            np.testing.assert_array_equal(
                case.trajectory("test", 0)[0].numpy(),
                np.arange(200, 218).reshape(3, 2, 3, 1),
            )

    def test_unknown_physical_timeline_uses_step_label(self):
        """This test aims to verify that Well comparison plots do not invent a common timestep.

        Test ID: MC19
        Given: A plot description with no shared physical timeline.
        When: Plot a forecast comparison.
        Expect: The horizontal axis says Autoregressive step without a delta time.
        Why: External trajectories may have different physical observation times.
        """
        case = SimpleNamespace(name="well", fold=0, times=None)
        stats = self.evaluation_stats()
        figure = metric_plots.metric_comparison_figure(
            case, {"FNO": stats}, 2, 2, vorticity=False
        )
        self.addCleanup(plt.close, figure)
        self.assertEqual(figure.axes[0].get_xlabel(), "Autoregressive step")

    def test_comparison_rejects_different_saved_membership(self):
        """This test aims to verify that comparison rejects inconsistent saved record roles.

        Test ID: MC20
        Given: A generated case and a valid run snapshot with swapped train/test roles.
        When: Validate the run's comparison data contract.
        Expect: A same-membership error occurs before checkpoint evaluation.
        Why: Model curves must summarize exactly the same test identities.
        """
        with tempfile.TemporaryDirectory() as temporary:
            case = load_source_case(generated_spec(Path(temporary)), 0)
            changed = deepcopy(case.snapshot)
            roles = changed["membership"]
            roles["train"], roles["test"] = roles["test"], roles["train"]
            directory = Path(temporary) / "run"
            directory.mkdir()
            (directory / "data.json").write_text(json.dumps(changed))
            runs = [(saved_settings(case), directory, directory / "best.ckpt")]
            with self.assertRaisesRegex(
                ValueError, "same saved source, task, membership"
            ):
                saved_models.check_comparison_data(runs, case)

    def test_comparison_output_alias_cannot_write_into_raw_well(self):
        """This test aims to verify that comparison output aliases cannot write raw Well data.

        Test ID: MC21
        Given: A Well run whose artifact comparisons directory symlinks to the raw collection.
        When: Request its default comparison figure with evaluation deliberately forbidden.
        Expect: Path overlap is rejected before evaluating models or writing an image.
        Why: Disjoint declared artifact roots do not make symlinked output children safe.
        """
        with tempfile.TemporaryDirectory() as temporary:
            spec = well_spec(Path(temporary))
            for native, offset in (("train", 0), ("valid", 100), ("test", 200)):
                write_well(spec.source.data_path / "data" / native / "tiny.h5", offset)
            case = load_source_case(spec, 0)
            directory = spec.artifact_path / "runs" / "fixture"
            directory.mkdir(parents=True)
            (directory / "data.json").write_text(json.dumps(case.snapshot))
            (spec.artifact_path / "comparisons").symlink_to(
                spec.source.data_path, target_is_directory=True
            )
            runs = [(saved_settings(case), directory, directory / "best.ckpt")]
            with (
                patch.object(comparison, "saved_runs", return_value=runs),
                patch.object(
                    comparison,
                    "_evaluate_model",
                    side_effect=AssertionError("evaluation"),
                ),
                self.assertRaisesRegex(ValueError, "must not overlap"),
            ):
                comparison.compare(spec.artifact_path, 0)
            self.assertFalse((spec.source.data_path / "fold-0-metrics.png").exists())


if __name__ == "__main__":
    unittest.main()
