"""Check saved pretraining histories and their separate diagnostic figures."""

import csv
from pathlib import Path
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from operatorbench.visualization import experiment_plots, run_plots

PRETRAIN_METRICS = ("pretrain/loss", "pretrain/task", "pretrain/velocity")
JOINT_METRICS = ("train/task_per_step", "val/task_per_step", "val/relative_l2_full")


def write_rows(stage, version, rows):
    """Write an explicit Lightning-style CSV for one stage and logger version."""
    path = stage / "metrics" / f"version_{version}" / "metrics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "epoch",
                "step",
                *PRETRAIN_METRICS,
                *JOINT_METRICS,
                "test/relative_l2_full",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)


class PretrainingDiagnosticTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="pretraining-diagnostics-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write_pretraining_history(self):
        """Write independently known total, task and weighted-velocity values."""
        write_rows(
            self.root / "pretraining",
            0,
            [
                {
                    "epoch": 0,
                    "pretrain/loss": 3,
                    "pretrain/task": 2,
                    "pretrain/velocity": 1,
                },
                {
                    "epoch": 1,
                    "pretrain/loss": 2,
                    "pretrain/task": 1.5,
                    "pretrain/velocity": 0.5,
                },
            ],
        )

    def write_joint_history(self):
        """Write known ordinary training and validation histories."""
        write_rows(
            self.root,
            0,
            [
                {
                    "epoch": 0,
                    "train/task_per_step": 4,
                    "val/task_per_step": 5,
                    "val/relative_l2_full": 6,
                },
                {
                    "epoch": 1,
                    "train/task_per_step": 3,
                    "val/task_per_step": 4,
                    "val/relative_l2_full": 5,
                },
            ],
        )

    def test_pretraining_epoch_zero_and_zero_values_are_retained(self):
        """This test aims to verify that pretraining_series retains epoch zero and zero-valued metrics.

        Test ID: PD01
        Given: A complete pretraining epoch zero with all three losses equal to zero.
        When: Read the saved pretraining history without any joint logs.
        Expect: Each of the three metric dictionaries contains exactly epoch zero with value zero.
        Why: A valid zero objective must not be mistaken for an absent CSV entry.
        """
        write_rows(
            self.root / "pretraining",
            0,
            [
                {
                    "epoch": 0,
                    "pretrain/loss": 0,
                    "pretrain/task": 0,
                    "pretrain/velocity": 0,
                }
            ],
        )
        series = run_plots.pretraining_series(self.root)
        self.assertEqual(series, {name: {0: 0.0} for name in PRETRAIN_METRICS})

    def test_resume_prunes_each_stage_in_numeric_version_order(self):
        """This test aims to verify that loss_series prunes resumed histories independently by stage.

        Test ID: PD02
        Given: Pretraining versions zero, two and ten restart at epochs zero, two and one;
        a separate joint version ten restarts joint training at epoch zero.
        When: Read both histories from the run directory.
        Expect: Pretraining retains epochs zero and one with totals eight and five;
        joint training retains only its resumed epoch zero with value eleven.
        Why: Numeric version ordering and stage-local pruning must prevent stale tails or joint epochs from changing pretraining.
        """
        stage = self.root / "pretraining"
        write_rows(
            stage,
            0,
            [
                {
                    "epoch": epoch,
                    "pretrain/loss": total,
                    "pretrain/task": total - 1,
                    "pretrain/velocity": 1,
                }
                for epoch, total in enumerate((8, 6, 4, 2))
            ],
        )
        write_rows(
            stage,
            2,
            [
                {
                    "epoch": 2,
                    "pretrain/loss": 3,
                    "pretrain/task": 2,
                    "pretrain/velocity": 1,
                },
                {
                    "epoch": 3,
                    "pretrain/loss": 2.5,
                    "pretrain/task": 2,
                    "pretrain/velocity": 0.5,
                },
            ],
        )
        write_rows(
            stage,
            10,
            [
                {
                    "epoch": 1,
                    "pretrain/loss": 5,
                    "pretrain/task": 4,
                    "pretrain/velocity": 1,
                }
            ],
        )
        self.write_joint_history()
        write_rows(
            self.root,
            10,
            [
                {
                    "epoch": 0,
                    "train/task_per_step": 11,
                    "val/task_per_step": 12,
                    "val/relative_l2_full": 13,
                }
            ],
        )
        series = run_plots.loss_series(self.root)
        self.assertEqual(series["pretrain/loss"], {0: 8.0, 1: 5.0})
        self.assertEqual(series["pretrain/task"], {0: 7.0, 1: 4.0})
        self.assertEqual(series["pretrain/velocity"], {0: 1.0, 1: 1.0})
        self.assertEqual(series["train/task_per_step"], {0: 11.0})
        self.assertEqual(series["val/task_per_step"], {0: 12.0})
        self.assertEqual(series["val/relative_l2_full"], {0: 13.0})

    def test_unrelated_new_versions_do_not_erase_pretraining_history(self):
        """This test aims to verify that pretraining_series ignores versions without epoch pretraining metrics.

        Test ID: PD03
        Given: A valid two-epoch history followed by an empty CSV, a step-only row or a test-only row.
        When: Read the saved pretraining history for each newer-version case.
        Expect: Total pretraining losses remain three and two at epochs zero and one.
        Why: Logger creation, step records and evaluation must not erase a completed stage's epoch history.
        """
        self.write_pretraining_history()
        rows_by_kind = {
            "empty": [],
            "step_only": [
                {
                    "step": 100,
                    "pretrain/loss": "nan",
                    "pretrain/task": 200,
                    "pretrain/velocity": 300,
                }
            ],
            "test_only": [{"epoch": 0, "test/relative_l2_full": 0.2}],
        }
        for kind, rows in rows_by_kind.items():
            with self.subTest(kind=kind):
                write_rows(self.root / "pretraining", 1, rows)
                series = run_plots.pretraining_series(self.root)
                self.assertEqual(series["pretrain/loss"], {0: 3.0, 1: 2.0})

    def test_joint_only_run_keeps_its_existing_plot(self):
        """This test aims to verify that absent pretraining logs preserve ordinary joint-run diagnostics.

        Test ID: PD04
        Given: A run with complete joint training and validation metrics and no pretraining logs.
        When: Read both metric stages and save its ordinary loss plot.
        Expect: All pretraining series are empty, joint values are unchanged, loss.png exists
        and no pretraining.png is created.
        Why: FNO, SNO and runs with disabled pretraining must retain their existing reporting path.
        """
        self.write_joint_history()
        self.assertEqual(
            run_plots.pretraining_series(self.root),
            {name: {} for name in PRETRAIN_METRICS},
        )
        series = run_plots.loss_series(self.root)
        self.assertEqual(set(series), set(PRETRAIN_METRICS + JOINT_METRICS))
        self.assertEqual(series["train/task_per_step"], {0: 4.0, 1: 3.0})
        for name in PRETRAIN_METRICS:
            self.assertEqual(series[name], {})
        run_plots.save_loss_plot(self.root, "mse")
        self.assertTrue((self.root / "plots/loss.png").is_file())
        self.assertFalse((self.root / "plots/pretraining.png").exists())

    def test_nonfinite_pretraining_epoch_values_are_rejected(self):
        """This test aims to verify that pretraining_series rejects every nonfinite diagnostic value.

        Test ID: PD05
        Given: Each recorded pretraining metric in turn contains NaN or either infinity at epoch zero.
        When: Read the complete three-metric history.
        Expect: ValueError identifies the affected metric for every nonfinite example.
        Why: Invalid saved objectives must not silently produce misleading curves or seed summaries.
        """
        for name in PRETRAIN_METRICS:
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(metric=name, value=value):
                    row = {
                        "epoch": 0,
                        "pretrain/loss": 3,
                        "pretrain/task": 2,
                        "pretrain/velocity": 1,
                    }
                    row[name] = value
                    write_rows(self.root / "pretraining", 0, [row])
                    with self.assertRaisesRegex(ValueError, name):
                        run_plots.pretraining_series(self.root)

    def test_partial_or_misaligned_pretraining_histories_are_rejected(self):
        """This test aims to verify that pretraining_series requires all three diagnostics on identical epoch axes.

        Test ID: PD06
        Given: One pretraining metric is absent entirely or misses the second of two epochs.
        When: Read each incomplete saved history.
        Expect: Every case raises ValueError identifying pretraining instead of returning partial curves.
        Why: Total, task and velocity diagnostics must describe the same recorded training epochs.
        """
        complete = {
            "epoch": 0,
            "pretrain/loss": 3,
            "pretrain/task": 2,
            "pretrain/velocity": 1,
        }
        for name in PRETRAIN_METRICS:
            with self.subTest(absent_metric=name):
                row = dict(complete)
                del row[name]
                write_rows(self.root / "pretraining", 0, [row])
                with self.assertRaisesRegex(ValueError, "pretrain"):
                    run_plots.pretraining_series(self.root)
        for name in PRETRAIN_METRICS:
            with self.subTest(missing_second_epoch=name):
                row = dict(complete, epoch=1)
                del row[name]
                write_rows(self.root / "pretraining", 0, [complete, row])
                with self.assertRaisesRegex(ValueError, "pretrain"):
                    run_plots.pretraining_series(self.root)

    def test_pretraining_panels_show_their_own_metric_values(self):
        """This test aims to verify that plot_pretraining_curves labels and plots each diagnostic independently.

        Test ID: PD07
        Given: Unordered epochs two and zero with distinct total, task and weighted-velocity values.
        When: Create the dedicated pretraining figure.
        Expect: Its three panels contain the correct sorted values, explicit diagnostic titles
        and the Pretraining epoch horizontal label.
        Why: A total objective, prediction loss and weighted penalty must not be confused or share joint-stage epochs.
        """
        series = {
            "pretrain/loss": {2: 3.0, 0: 7.0},
            "pretrain/task": {2: 2.0, 0: 5.0},
            "pretrain/velocity": {2: 1.0, 0: 2.0},
        }
        figure, axes = experiment_plots.plot_pretraining_curves(series, "mse")
        self.addCleanup(plt.close, figure)
        self.assertEqual(len(axes), 3)
        expected = (
            ("Total pretraining loss", [7.0, 3.0], "Objective value"),
            ("One-step prediction loss", [5.0, 2.0], "mse"),
            ("Weighted velocity penalty", [2.0, 1.0], "Objective value"),
        )
        for axis, (title, values, ylabel) in zip(axes, expected):
            self.assertEqual(axis.get_title(), title)
            self.assertEqual(axis.get_xlabel(), "Pretraining epoch")
            self.assertEqual(axis.get_ylabel(), ylabel)
            self.assertEqual(len(axis.lines), 1)
            np.testing.assert_array_equal(axis.lines[0].get_xdata(), [0, 2])
            np.testing.assert_array_equal(axis.lines[0].get_ydata(), values)

    def test_pretraining_png_can_be_saved_before_joint_training(self):
        """This test aims to verify that save_pretraining_plot publishes a standalone PNG before joint logs exist.

        Test ID: PD08
        Given: Complete two-epoch pretraining metrics and no joint metric directory.
        When: Save the dedicated pretraining figure.
        Expect: plots/pretraining.png decodes as a finite nonempty image and joint logs remain absent.
        Why: Completed pretraining diagnostics must be available even if joint training has not started or fails.
        """
        self.write_pretraining_history()
        run_plots.save_pretraining_plot(self.root, "mse")
        image = plt.imread(self.root / "plots/pretraining.png")
        self.assertGreater(image.size, 0)
        self.assertTrue(np.isfinite(image).all())
        self.assertFalse((self.root / "metrics").exists())

    def test_loss_replot_also_saves_a_separate_pretraining_png(self):
        """This test aims to verify that save_loss_plot regenerates separate joint and pretraining figures.

        Test ID: PD09
        Given: A run with complete saved joint and pretraining histories.
        When: Regenerate its loss figures.
        Expect: Both loss.png and pretraining.png decode as finite nonempty images.
        Why: Saved-run plotting must expose pretraining diagnostics while preserving the existing joint loss artifact.
        """
        self.write_joint_history()
        self.write_pretraining_history()
        run_plots.save_loss_plot(self.root, "mse")
        for name in ("loss.png", "pretraining.png"):
            with self.subTest(filename=name):
                image = plt.imread(self.root / "plots" / name)
                self.assertGreater(image.size, 0)
                self.assertTrue(np.isfinite(image).all())

    def test_standalone_pretraining_plot_requires_history(self):
        """This test aims to verify that save_pretraining_plot rejects an absent history.

        Test ID: PD10
        Given: A run directory containing no pretraining metric CSVs.
        When: Explicitly request its dedicated pretraining plot.
        Expect: ValueError identifies missing pretraining and no pretraining.png is published.
        Why: An explicit stage diagnostic must not fabricate a blank plot as evidence of completed training.
        """
        with self.assertRaisesRegex(ValueError, "pretrain"):
            run_plots.save_pretraining_plot(self.root, "mse")
        self.assertFalse((self.root / "plots/pretraining.png").exists())


if __name__ == "__main__":
    unittest.main()
