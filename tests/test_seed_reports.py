"""Verify repeated-run reductions with independent small numerical reports."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np

from operatorbench.data.case_data import load_source_case
from operatorbench.inference.seed_reports import aggregate_seed_reports, _rollout_figure

from test_well_baseline import baseline_spec


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report_fixture(root):
    """Write declared runs with distinct seed, trajectory and pooled variations."""
    case = load_source_case(baseline_spec(root), 0)
    snapshot = case.snapshot
    matrices = {
        17: np.array([[1, 2, 3], [3, 6, 9]], dtype=np.float64),
        29: np.array([[5, 4, 6], [7, 8, 12]], dtype=np.float64),
    }
    reports = {}
    for seed_index, (seed, matrix) in enumerate(matrices.items()):
        report = {
            "seed": seed,
            "dataset": case.name,
            "trajectories": 2,
            "history": 2,
            "forecast_steps": 3,
            "models": {},
        }
        for label in ("FNO", "SNO", "LSNO"):
            directory = root / f"seed-{seed}" / "runs" / label.lower()
            parameters = (
                {"in_channels": 5, "out_channels": 2}
                if label == "FNO"
                else {
                    "history": 2,
                    "channels_per_frame": 2,
                    "static_channels": 1,
                    "grid_size": [2, 3],
                    "shears": [],
                }
            )
            configuration = {
                "data": {
                    "workers": 1,
                    "cases": [
                        {
                            "name": case.name,
                            "artifact_path": str(directory.parent),
                            "source": snapshot["source"],
                            "split": snapshot["split"],
                            "task": snapshot["task"],
                            "folds": [0],
                        }
                    ],
                },
                "model": {"model": label.lower(), "parameters": parameters},
                "training": {
                    "loss": "mse",
                    "epochs": 2,
                    "normalization": "max_abs",
                    "rollout_steps": 1,
                },
                "pretraining": {"enabled": False},
                "execution": {"accelerator": "cpu", "devices": 1, "workers": 0},
                "run": {
                    "name": f"study-{label.lower()}",
                    "seed": seed,
                    "case": case.name,
                    "fold": 0,
                    "test_checkpoint": "best",
                },
            }
            write_json(directory / "config.json", configuration)
            write_json(directory / "run.json", {"status": "completed"})
            write_json(directory / "data.json", snapshot)
            rows = []
            for index, ref in enumerate(snapshot["membership"]["test"]):
                full = float(matrix[index, 0])
                rows.append(
                    {
                        "test_index": index,
                        **ref,
                        "relative_l2_full": full,
                        "l1": 2 * full,
                        "l2": 3 * full,
                    }
                )
            summary = {
                "seed": seed,
                "model": label,
                "dataset": case.name,
                "trajectories": 2,
                "history": 2,
                "forecast_steps": 3,
                "prediction_units": "physical",
                "checkpoint": "checkpoints/best-epoch=0.ckpt",
                "relative_l2_per_step_mean": matrix.mean(axis=0).tolist(),
                "relative_l2_per_step_std": matrix.std(axis=0).tolist(),
                "full_relative_l2_mean": float(matrix[:, 0].mean()),
                "l1_mean": float(2 * matrix[:, 0].mean()),
                "l2_mean": float(3 * matrix[:, 0].mean()),
                "mean_square": float(seed_index * 4 + 2),
                "reference_mean_square": 9.0,
                "peak_ratio": float(seed_index * 4 + 3),
            }
            write_json(directory / "evaluation" / "metrics.json", summary)
            write_csv(directory / "evaluation" / "per_trajectory.csv", rows)
            np.save(
                directory / "evaluation" / "per_trajectory_step_errors.npy",
                matrix,
                allow_pickle=False,
            )
            write_csv(
                directory / "metrics" / "version_0" / "metrics.csv",
                [
                    {
                        "epoch": epoch,
                        "train/task_per_step": 1 + epoch + seed_index * 4,
                        "val/task_per_step": 2 + epoch + seed_index * 4,
                        "val/relative_l2_full": 3 + epoch + seed_index * 4,
                    }
                    for epoch in range(2)
                ],
            )
            report["models"][label] = {**summary, "run_directory": str(directory)}
        destination = root / f"seed-{seed}" / "campaign" / "evaluation"
        write_json(destination / "metrics.json", report)
        reports[seed] = destination
    return reports


class SeedReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="seed-reports-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.reports = report_fixture(self.root)
        self.output = self.root / "aggregate"

    def alter_run(self, seed, label, relative, operation):
        campaign = json.loads((self.reports[seed] / "metrics.json").read_text())
        directory = Path(campaign["models"][label]["run_directory"])
        path = directory / relative
        value = json.loads(path.read_text())
        operation(value)
        write_json(path, value)

    def test_scalar_metrics_average_seed_means(self):
        """This test aims to verify that scalar metrics report mean and SD of seed means.

        Test ID: SMET01
        Given: Seed trajectory means two and six with equally sized official test roles.
        When: Aggregate both explicit seed reports.
        Expect: Full-rollout relative L2 has mean four and seed SD two for every model.
        Why: Trajectory variation must not be mistaken for variation between training repetitions.
        """
        aggregate_seed_reports(self.reports, self.output)
        summary = json.loads((self.output / "metrics.json").read_text())
        self.assertEqual(summary["seeds"], [17, 29])
        for model in summary["models"].values():
            self.assertEqual(
                model["metrics"]["full_relative_l2"], {"mean": 4.0, "seed_std": 2.0}
            )
            self.assertEqual(model["metrics"]["l1"], {"mean": 8.0, "seed_std": 4.0})

    def test_rollout_uncertainty_uses_seed_averaged_trajectory_errors(self):
        """This test aims to verify that rollout SD describes test trajectories after seed averaging.

        Test ID: SMET02
        Given: Two-seed errors whose trajectory SD differs from seed SD and pooled SD.
        When: Aggregate rollout error matrices.
        Expect: Means are [4,5,7.5], trajectory SD [1,2,3] and seed SD [2,1,1.5].
        Why: Pooling repetitions and trajectories would describe a different uncertainty population.
        """
        aggregate_seed_reports(self.reports, self.output)
        summary = json.loads((self.output / "metrics.json").read_text())
        for label, model in summary["models"].items():
            np.testing.assert_array_equal(
                model["relative_l2_per_step_mean"], [4, 5, 7.5]
            )
            np.testing.assert_array_equal(
                model["relative_l2_per_step_trajectory_std"], [1, 2, 3]
            )
            np.testing.assert_array_equal(
                model["relative_l2_per_step_seed_std"], [2, 1, 1.5]
            )
            means = np.load(
                self.output / f"{label.lower()}-per_trajectory_step_errors_mean.npy"
            )
            np.testing.assert_array_equal(means, [[3, 3, 4.5], [5, 7, 10.5]])

    def test_single_seed_has_zero_seed_sd_and_retains_trajectory_sd(self):
        """This test aims to verify that a configured single seed remains a defined population.

        Test ID: SMET03
        Given: Only seed 17 is explicitly selected while a second report exists nearby.
        When: Aggregate that one report.
        Expect: Seed SD is zero and trajectory SD is [1,2,3].
        Why: Explicit selection must not discover other runs or replace trajectory variability.
        """
        aggregate_seed_reports({17: self.reports[17]}, self.output)
        model = json.loads((self.output / "metrics.json").read_text())["models"]["FNO"]
        self.assertEqual(model["metrics"]["full_relative_l2"]["seed_std"], 0.0)
        np.testing.assert_array_equal(model["relative_l2_per_step_seed_std"], [0, 0, 0])
        np.testing.assert_array_equal(
            model["relative_l2_per_step_trajectory_std"], [1, 2, 3]
        )

    def test_loss_curves_average_matching_epochs_over_seeds(self):
        """This test aims to verify that loss CSVs and comparison figures include seed uncertainty.

        Test ID: SMET04
        Given: Two matching epoch axes with training losses [1,2] and [5,6].
        When: Aggregate saved losses and render report artifacts.
        Expect: Training means [3,4], SD [2,2] and individual plus combined PNGs.
        Why: Model comparisons need the same repeated-run reduction as scalar summaries.
        """
        aggregate_seed_reports(self.reports, self.output)
        with (self.output / "loss_curves.csv").open(newline="") as file:
            rows = [
                row
                for row in csv.DictReader(file)
                if row["model"] == "FNO" and row["metric"] == "train/task_per_step"
            ]
        self.assertEqual([float(row["mean"]) for row in rows], [3, 4])
        self.assertEqual([float(row["seed_std"]) for row in rows], [2, 2])
        for filename in (
            "metrics.csv",
            "per_seed_metrics.csv",
            "per_step.csv",
            "rollout.png",
            "metrics.png",
            "loss.png",
            "fno-rollout.png",
            "sno-rollout.png",
            "lsno-rollout.png",
        ):
            self.assertTrue((self.output / filename).is_file(), filename)

    def test_rejects_noninteger_seed_keys(self):
        """This test aims to verify that report seeds require Python integer identities.

        Test ID: SMET05
        Given: Boolean, string or floating-point seed keys.
        When: Request aggregation.
        Expect: A ValueError before any aggregate files are created.
        Why: Coercible values must not silently alias explicitly configured integer repetitions.
        """
        for seed in (True, "17", 17.0):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, "seed"):
                    aggregate_seed_reports({seed: self.reports[17]}, self.output)
                self.assertFalse(self.output.exists())

    def test_rejects_missing_model(self):
        """This test aims to verify that every selected seed contains all three compared models.

        Test ID: SMET06
        Given: Seed 29 has no LSNO report.
        When: Aggregate both repetitions.
        Expect: A ValueError identifying incomplete model coverage before publication.
        Why: Different seed populations across models make their averages incomparable.
        """
        path = self.reports[29] / "metrics.json"
        report = json.loads(path.read_text())
        del report["models"]["LSNO"]
        write_json(path, report)
        with self.assertRaisesRegex(ValueError, "FNO/SNO/LSNO"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_different_experiment_settings(self):
        """This test aims to verify that aggregation refuses changed training settings across seeds.

        Test ID: SMET07
        Given: Seed 29 changes the FNO learning rate while retaining the same official data.
        When: Aggregate repetitions.
        Expect: A ValueError identifies differing experiment settings.
        Why: Architectural or optimization changes are separate experiments, not seed repetitions.
        """
        self.alter_run(
            29,
            "FNO",
            "config.json",
            lambda config: config["training"].update(learning_rate=0.03),
        )
        with self.assertRaisesRegex(ValueError, "experiment settings"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_different_saved_membership(self):
        """This test aims to verify that seed comparisons use identical saved official identities.

        Test ID: SMET08
        Given: Seed 29 swaps the order of its two saved FNO test records.
        When: Aggregate repetitions.
        Expect: A ValueError identifies a saved membership mismatch.
        Why: Elementwise averaging must align scientific trajectories exactly.
        """
        self.alter_run(
            29,
            "FNO",
            "data.json",
            lambda snapshot: snapshot["membership"]["test"].reverse(),
        )
        with self.assertRaisesRegex(ValueError, "membership"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_misordered_metric_identities(self):
        """This test aims to verify that metric rows retain the saved trajectory order.

        Test ID: SMET09
        Given: The CSV rows are reversed while the saved source membership stays unchanged.
        When: Aggregate FNO reports.
        Expect: A ValueError identifies differing ordered test identities.
        Why: A correctly shaped error matrix cannot establish record alignment by itself.
        """
        report = json.loads((self.reports[17] / "metrics.json").read_text())
        path = (
            Path(report["models"]["FNO"]["run_directory"])
            / "evaluation"
            / "per_trajectory.csv"
        )
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        write_csv(path, list(reversed(rows)))
        with self.assertRaisesRegex(ValueError, "ordered test identities"):
            aggregate_seed_reports(self.reports, self.output)

    def test_rejects_wrong_error_matrix_shape(self):
        """This test aims to verify that all rollout matrices cover every declared forecast step.

        Test ID: SMET10
        Given: A float64 error matrix omits the final forecast step.
        When: Aggregate saved reports.
        Expect: A ValueError gives the required (two trajectories, three steps) shape.
        Why: Truncated rollout errors must not be averaged into a full-horizon result.
        """
        report = json.loads((self.reports[17] / "metrics.json").read_text())
        path = (
            Path(report["models"]["FNO"]["run_directory"])
            / "evaluation"
            / "per_trajectory_step_errors.npy"
        )
        np.save(path, np.ones((2, 2), dtype=np.float64))
        with self.assertRaisesRegex(ValueError, "shape"):
            aggregate_seed_reports(self.reports, self.output)

    def test_rejects_nonfinite_or_negative_errors(self):
        """This test aims to verify that rollout error arrays contain finite nonnegative norms.

        Test ID: SMET11
        Given: A correctly shaped matrix containing NaN, infinity or a negative norm.
        When: Aggregate saved reports.
        Expect: Each invalid matrix raises before report publication.
        Why: Invalid norms must not silently corrupt seed and trajectory summaries.
        """
        report = json.loads((self.reports[17] / "metrics.json").read_text())
        path = (
            Path(report["models"]["FNO"]["run_directory"])
            / "evaluation"
            / "per_trajectory_step_errors.npy"
        )
        for value in (np.nan, np.inf, -1.0):
            with self.subTest(value=value):
                errors = np.ones((2, 3), dtype=np.float64)
                errors[0, 0] = value
                np.save(path, errors)
                with self.assertRaisesRegex(ValueError, "finite nonnegative"):
                    aggregate_seed_reports(self.reports, self.output)
                self.assertFalse(self.output.exists())

    def test_rejects_different_epoch_axes(self):
        """This test aims to verify that seed loss curves share exact recorded epoch axes.

        Test ID: SMET12
        Given: Seed 29 records only epoch zero while the other run records zero and one.
        When: Aggregate repeated training curves.
        Expect: A ValueError identifies differing loss epoch axes.
        Why: Missing epochs must not be interpolated or excluded to fabricate comparable curves.
        """
        report = json.loads((self.reports[29] / "metrics.json").read_text())
        path = (
            Path(report["models"]["FNO"]["run_directory"])
            / "metrics"
            / "version_0"
            / "metrics.csv"
        )
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        write_csv(path, rows[:1])
        with self.assertRaisesRegex(ValueError, "epoch axes"):
            aggregate_seed_reports(self.reports, self.output)

    def test_rejects_output_overlapping_raw_data(self):
        """This test aims to verify that aggregate publication cannot write into native data.

        Test ID: SMET13
        Given: A valid repeated experiment and a destination inside its raw collection.
        When: Publish aggregated metrics and figures.
        Expect: A ValueError before creating the requested destination.
        Why: Analysis artifacts must not contaminate an external authoritative source.
        """
        output = self.root / "raw" / "aggregate"
        with self.assertRaisesRegex(ValueError, "raw Well"):
            aggregate_seed_reports(self.reports, output)
        self.assertFalse(output.exists())

    def test_rejects_incomplete_saved_run(self):
        """This test aims to verify that stale reports cannot make a failed run count as completed.

        Test ID: SMET14
        Given: A failed FNO run still has scalar and rollout reports from an earlier attempt.
        When: Aggregate repetitions.
        Expect: A ValueError requires a completed model run.
        Why: Every requested model and seed must finish before publishing its comparison.
        """
        self.alter_run(
            17, "FNO", "run.json", lambda metadata: metadata.update(status="failed")
        )
        with self.assertRaisesRegex(ValueError, "completed model run"):
            aggregate_seed_reports(self.reports, self.output)

    def test_rejects_different_reference_statistics(self):
        """This test aims to verify that fixed official test fields retain identical reference metrics.

        Test ID: SMET15
        Given: Seed 29 claims a different reference mean square in matching campaign and model reports.
        When: Aggregate repetitions with otherwise identical source declarations.
        Expect: A ValueError identifies the differing reference statistic.
        Why: Repetitions change trained predictions, not the physical test reference values.
        """
        path = self.reports[29] / "metrics.json"
        report = json.loads(path.read_text())
        report["models"]["FNO"]["reference_mean_square"] = 10.0
        write_json(path, report)
        self.alter_run(
            29,
            "FNO",
            "evaluation/metrics.json",
            lambda summary: summary.update(reference_mean_square=10.0),
        )
        with self.assertRaisesRegex(ValueError, "reference mean square"):
            aggregate_seed_reports(self.reports, self.output)

    def test_rejects_output_inside_input_seed_report(self):
        """This test aims to verify that aggregate files cannot be nested in an input seed report.

        Test ID: SMET16
        Given: The aggregate destination is inside seed 17's authoritative report directory.
        When: Request report publication.
        Expect: A ValueError before the nested destination is created.
        Why: Aggregated products must not be mistaken for an individual repetition's outputs.
        """
        output = self.reports[17] / "aggregate"
        with self.assertRaisesRegex(ValueError, "inside an input"):
            aggregate_seed_reports(self.reports, output)
        self.assertFalse(output.exists())

    def test_rollout_renderer_draws_trajectory_standard_deviation(self):
        """This test aims to verify that rollout error bars draw trajectory SD rather than seed SD.

        Test ID: SMET17
        Given: Mean errors [4,5], trajectory SD [1,2] and deliberately different seed SD [20,30].
        When: Render the aggregate FNO rollout curve in percentage coordinates.
        Expect: Centers [400,500], lower bounds [300,300] and upper bounds [500,700].
        Why: Correct stored statistics are insufficient if comparison figures draw the wrong uncertainty.
        """
        figure = _rollout_figure(
            {
                "FNO": {
                    "relative_l2_per_step_mean": [4, 5],
                    "relative_l2_per_step_trajectory_std": [1, 2],
                    "relative_l2_per_step_seed_std": [20, 30],
                }
            },
            "physical_problem",
            2,
            [17, 29],
        )
        try:
            axis = figure.axes[0]
            line = next(line for line in axis.lines if line.get_label() == "FNO")
            np.testing.assert_array_equal(line.get_xdata(), [1, 2])
            np.testing.assert_array_equal(line.get_ydata(), [400, 500])
            segments = np.asarray(axis.collections[0].get_segments())
            np.testing.assert_array_equal(segments[:, :, 0], [[1, 1], [2, 2]])
            np.testing.assert_array_equal(segments[:, :, 1], [[300, 500], [300, 700]])
        finally:
            plt.close(figure)

    def test_rejects_output_at_input_model_report(self):
        """This test aims to verify that aggregate publication cannot replace a model report.

        Test ID: SMET18
        Given: The output directory is seed 17's existing FNO evaluation directory.
        When: Request repeated-run aggregation.
        Expect: A ValueError before writing, with every input report byte unchanged.
        Why: Protecting only campaign reports would allow overwriting their referenced model inputs.
        """
        campaign = json.loads((self.reports[17] / "metrics.json").read_text())
        output = Path(campaign["models"]["FNO"]["run_directory"]) / "evaluation"
        before = {
            path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()
        }
        with self.assertRaisesRegex(ValueError, "inside an input.*report"):
            aggregate_seed_reports(self.reports, output)
        after = {
            path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()
        }
        self.assertEqual(after, before)

    def test_rejects_output_file_symlink_into_input_model_report(self):
        """This test aims to verify that each aggregate filename resolves outside input reports.

        Test ID: SMET19
        Given: A separate output directory has metrics.json linked to seed 29's LSNO metric input.
        When: Request aggregation with otherwise valid independent output paths.
        Expect: A ValueError before writing, with every input report byte unchanged.
        Why: Validating only the output directory misses individual symlinks that overwrite source reports.
        """
        campaign = json.loads((self.reports[29] / "metrics.json").read_text())
        source = (
            Path(campaign["models"]["LSNO"]["run_directory"])
            / "evaluation"
            / "metrics.json"
        )
        self.output.mkdir()
        (self.output / "metrics.json").symlink_to(source)
        before = {
            path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()
        }
        with self.assertRaisesRegex(ValueError, "inside an input.*report"):
            aggregate_seed_reports(self.reports, self.output)
        after = {
            path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()
        }
        self.assertEqual(after, before)

    def test_rejects_empty_seed_selection(self):
        """This test aims to verify that aggregation requires at least one explicitly selected seed.

        Test ID: SMET20
        Given: An empty seed-to-report mapping despite nearby saved repetitions.
        When: Request aggregation.
        Expect: A ValueError before any aggregate files are created.
        Why: Missing selection must not trigger implicit discovery or publish an empty comparison.
        """
        with self.assertRaisesRegex(ValueError, "nonempty"):
            aggregate_seed_reports({}, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_seed_keys_outside_supported_range(self):
        """This test aims to verify that seed identities fit the configured unsigned 32-bit range.

        Test ID: SMET21
        Given: Integer seed keys below zero or above 4294967295.
        When: Request aggregation.
        Expect: A ValueError before any aggregate files are created.
        Why: An aggregate seed must be a valid reproducible training seed in the experiment pipeline.
        """
        for seed in (-1, 2**32):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, "seed"):
                    aggregate_seed_reports({seed: self.reports[17]}, self.output)
                self.assertFalse(self.output.exists())

    def test_rollout_error_bars_clip_only_the_lower_bound_at_zero(self):
        """This test aims to verify that rollout SD error bars stop at zero for nonnegative norms.

        Test ID: SMET22
        Given: Mean errors [0.1,0.2], trajectory SD [0.3,0.05] and smaller seed SD.
        When: Render the aggregate comparison in percentage coordinates.
        Expect: Error-bar bounds are [0,40] at step one and [15,25] at step two.
        Why: A negative lower statistical bound should not distort the nonnegative relative-error axis.
        """
        figure = _rollout_figure(
            {
                "FNO": {
                    "relative_l2_per_step_mean": [0.1, 0.2],
                    "relative_l2_per_step_trajectory_std": [0.3, 0.05],
                    "relative_l2_per_step_seed_std": [0.01, 0.01],
                }
            },
            "physical_problem",
            2,
            [17, 29],
        )
        try:
            axis = figure.axes[0]
            segments = np.asarray(axis.collections[0].get_segments())
            np.testing.assert_allclose(segments[:, :, 1], [[0, 40], [15, 25]])
            self.assertEqual(axis.get_ylim()[0], 0)
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
