"""Keep native forecast reports usable when one reference channel is zero."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from operatorbench.data.case_data import load_source_case
from operatorbench.experiments.experiment_config import load_experiment, selected_case
from operatorbench.inference.seed_reports import aggregate_seed_reports

from test_seed_reports import report_fixture
from test_train_well_script import train_well


def zero_channel_fixture(root):
    """Reuse declared seed reports, with zero imaginary pressure in test only."""
    reports = report_fixture(root)
    with h5py.File(root / "raw" / "data" / "test" / "tiny.h5", "r+") as handle:
        handle["t0_fields/pressure_im"][:] = 0.0
    return reports


def evaluate_fixture_run(reports, seed, label, *, imaginary_error=0.0, plot_count=0):
    """Run native report writers with exact real pressure and a declared imaginary error."""
    campaign = json.loads((reports[seed] / "metrics.json").read_text())
    directory = Path(campaign["models"][label]["run_directory"])
    settings = load_experiment(directory / "config.json")
    checkpoint = directory / "checkpoints" / "best-epoch=0.ckpt"

    def forecast(model, device, values, history, **options):
        prediction = values[history:].numpy().copy()
        prediction[..., 1] += imaginary_error
        return prediction

    with (
        patch.object(train_well, "_checkpoint", return_value=checkpoint),
        patch.object(train_well, "build_model", return_value=object()),
        patch.object(
            train_well, "restore_prediction_model", return_value=(object(), None)
        ),
        patch.object(train_well, "predict_trajectory", side_effect=forecast),
    ):
        output = train_well.evaluate_test(
            settings,
            directory,
            device="cpu",
            plot_count=plot_count,
            gif_stride=1,
            save_predictions=bool(plot_count),
        )
    return settings, output


def csv_rows(path):
    """Read generated numerical tables without reproducing their writer logic."""
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class ZeroChannelReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="zero-channel-reports-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reports = zero_channel_fixture(self.root)

    def test_exact_native_forecast_with_zero_channel_finishes_tables_and_field_plots(
        self,
    ):
        """This test aims to verify that evaluate_test completes exact zero-channel native forecasts.

        Test ID: ZCR01
        Given: Official Helmholtz test pressure with nonzero real and identically zero imaginary channels.
        When: Evaluate exact physical forecasts using real native reads, metrics, tables and image writers.
        Expect: All forecast errors are zero, peak ratio is one, and both channels have PNG/GIF artifacts.
        Why: A defined whole-field error must not fail because an optional channel peak ratio is undefined.
        """
        settings, output = evaluate_fixture_run(self.reports, 17, "FNO", plot_count=1)
        summary = json.loads((output / "metrics.json").read_text())
        self.assertEqual(summary["full_relative_l2_mean"], 0.0)
        self.assertEqual(summary["full_relative_l2_std"], 0.0)
        self.assertEqual(summary["l1_mean"], 0.0)
        self.assertEqual(summary["l2_mean"], 0.0)
        self.assertEqual(summary["peak_ratio"], 1.0)
        self.assertEqual(summary["peak_ratio_std"], 0.0)
        np.testing.assert_array_equal(
            summary["relative_l2_per_step_mean"], [0.0, 0.0, 0.0]
        )
        errors = np.load(output / "per_trajectory_step_errors.npy", allow_pickle=False)
        np.testing.assert_array_equal(errors, np.zeros((2, 3), dtype=np.float64))
        for row in csv_rows(output / "per_trajectory.csv"):
            for metric in ("relative_l2_full", "l1", "l2"):
                self.assertEqual(float(row[metric]), 0.0)
        for row in csv_rows(output / "per_step.csv"):
            self.assertEqual(float(row["relative_l2_mean"]), 0.0)
            self.assertEqual(float(row["relative_l2_std"]), 0.0)
        table = {row["metric"]: row for row in csv_rows(output / "metrics.csv")}
        self.assertEqual(float(table["peak_ratio"]["mean"]), 1.0)
        self.assertTrue(all(np.isfinite(float(row["mean"])) for row in table.values()))
        case = load_source_case(selected_case(settings), 0)
        for index in range(case.role_count("test")):
            prediction = np.load(
                output / "predictions" / f"trajectory-{index:04d}.npy",
                allow_pickle=False,
            )
            np.testing.assert_array_equal(prediction, case.test[index].targets)
        for channel in range(2):
            name = f"trajectory-0000-channel-{channel:03d}"
            self.assertEqual(
                (output / "plots" / f"{name}.png").read_bytes()[:8],
                b"\x89PNG\r\n\x1a\n",
            )
            self.assertIn(
                (output / "plots" / f"{name}.gif").read_bytes()[:6],
                (b"GIF87a", b"GIF89a"),
            )
        self.assertEqual(
            (output / "metrics.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n"
        )

    def test_forecast_error_in_zero_reference_channel_remains_in_full_and_step_metrics(
        self,
    ):
        """This test aims to verify that evaluate_test counts forecast error in zero reference channels.

        Test ID: ZCR02
        Given: Exact real pressure and a false constant imaginary prediction of one against zero.
        When: Compute native report metrics while peak ratios use only nonzero reference channels.
        Expect: Full and per-step relative L2 match independent positive norms while peak ratio stays one.
        Why: Making an optional diagnostic defined must not hide errors in an excluded peak channel.
        """
        settings, output = evaluate_fixture_run(
            self.reports, 17, "FNO", imaginary_error=1.0
        )
        case = load_source_case(selected_case(settings), 0)
        expected_full, expected_steps = [], []
        for trajectory in case.test:
            reference = trajectory.targets.astype(np.float64)
            difference = np.zeros_like(reference)
            difference[..., 1] = 1.0
            expected_full.append(np.linalg.norm(difference) / np.linalg.norm(reference))
            expected_steps.append(
                np.linalg.norm(difference.reshape(3, -1), axis=1)
                / np.linalg.norm(reference.reshape(3, -1), axis=1)
            )
        summary = json.loads((output / "metrics.json").read_text())
        self.assertGreater(summary["full_relative_l2_mean"], 0.0)
        self.assertAlmostEqual(summary["full_relative_l2_mean"], np.mean(expected_full))
        np.testing.assert_allclose(
            summary["relative_l2_per_step_mean"], np.mean(expected_steps, axis=0)
        )
        self.assertTrue(np.all(np.asarray(summary["relative_l2_per_step_mean"]) > 0))
        self.assertEqual(summary["peak_ratio"], 1.0)
        self.assertEqual(summary["peak_ratio_std"], 0.0)

    def test_zero_channel_native_reports_remain_finite_through_seed_aggregation(self):
        """This test aims to verify that aggregate_seed_reports accepts real zero-channel native reports.

        Test ID: ZCR03
        Given: Exact native forecasts for all three declared models and seeds 17 and 29.
        When: Replace the fixture's scalar reports with actual evaluation outputs and aggregate both seeds.
        Expect: Finite comparison tables and plots, zero forecast errors, and peak mean one with zero seed SD.
        Why: A local diagnostic fix must retain the saved scalar schema consumed by repeated experiments.
        """
        for seed, report in self.reports.items():
            campaign = json.loads((report / "metrics.json").read_text())
            for label, previous in campaign["models"].items():
                _, output = evaluate_fixture_run(self.reports, seed, label)
                summary = json.loads((output / "metrics.json").read_text())
                campaign["models"][label] = {
                    **summary,
                    "run_directory": previous["run_directory"],
                }
            (report / "metrics.json").write_text(
                json.dumps(campaign, allow_nan=False), encoding="utf-8"
            )
        output = aggregate_seed_reports(self.reports, self.root / "aggregate")
        aggregate = json.loads((output / "metrics.json").read_text())
        for label, result in aggregate["models"].items():
            with self.subTest(model=label):
                self.assertEqual(
                    result["metrics"]["peak_ratio"], {"mean": 1.0, "seed_std": 0.0}
                )
                self.assertEqual(
                    result["metrics"]["full_relative_l2"],
                    {"mean": 0.0, "seed_std": 0.0},
                )
                np.testing.assert_array_equal(
                    result["relative_l2_per_step_mean"], [0.0, 0.0, 0.0]
                )
        for row in csv_rows(output / "metrics.csv"):
            self.assertTrue(np.isfinite(float(row["mean"])))
            self.assertTrue(np.isfinite(float(row["seed_std"])))
        for name in (
            "metrics.csv",
            "per_seed_metrics.csv",
            "per_step.csv",
            "loss_curves.csv",
        ):
            self.assertTrue(csv_rows(output / name), name)
        for name in ("metrics.png", "rollout.png", "loss.png"):
            self.assertEqual((output / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
