"""Aggregate optional LSNO transport diagnostics without inventing other model curves."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from operatorbench.inference.seed_reports import aggregate_seed_reports

from test_seed_reports import report_fixture, write_csv, write_json

PRETRAINING_VALUES = {
    17: {
        "pretrain/loss": (4, 3, 2),
        "pretrain/task": (3, 2, 1),
        "pretrain/velocity": (1, 1, 1),
    },
    29: {
        "pretrain/loss": (8, 7, 6),
        "pretrain/task": (5, 5, 5),
        "pretrain/velocity": (3, 2, 1),
    },
}


def pretraining_rows(seed):
    """Write three distinct diagnostic curves whose seed means have hand-computable SDs."""
    return [
        {
            "epoch": epoch,
            **{
                metric: values[epoch]
                for metric, values in PRETRAINING_VALUES[seed].items()
            },
        }
        for epoch in range(3)
    ]


def model_directory(reports, seed, label):
    """Locate only the run explicitly named in the saved campaign report."""
    campaign = json.loads((reports[seed] / "metrics.json").read_text())
    return Path(campaign["models"][label]["run_directory"])


def pretraining_file(reports, seed, version=0):
    """Return the actual stage logger's versioned CSV path."""
    return (
        model_directory(reports, seed, "LSNO")
        / "pretraining"
        / "metrics"
        / f"version_{version}"
        / "metrics.csv"
    )


def read_rows(path):
    """Load a published CSV for independent numerical expectations."""
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class PretrainingSeedReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="pretraining-seed-reports-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reports = report_fixture(self.root)
        self.output = self.root / "aggregate"
        for seed in self.reports:
            path = model_directory(self.reports, seed, "LSNO") / "config.json"
            config = json.loads(path.read_text())
            config["pretraining"] = {"enabled": True, "epochs": 3}
            write_json(path, config)
            write_csv(pretraining_file(self.reports, seed), pretraining_rows(seed))

    def assert_aggregate_rejected(self):
        """Require a stage diagnostic error before any aggregate artifact is created."""
        with self.assertRaisesRegex(ValueError, "(?i)pretrain|epoch"):
            aggregate_seed_reports(self.reports, self.output)
        self.assertFalse(self.output.exists())

    def test_pretraining_curves_average_seed_means_with_independent_epoch_axes(self):
        """This test aims to verify that seed reports publish all LSNO pretraining means and population SDs.

        Test ID: PSR01
        Given: Two LSNO seeds with three pretraining epochs and three diagnostics, alongside two joint epochs.
        When: Aggregate complete saved reports using the actual CSV and figure writers.
        Expect: Hand-computed means/SDs, only LSNO pretraining rows, unchanged joint axes and a rendered PNG.
        Why: Optional stage diagnostics must average seeds without adding FNO/SNO zeros or reusing joint epochs.
        """
        aggregate_seed_reports(self.reports, self.output)
        rows = read_rows(self.output / "loss_curves.csv")
        self.assertEqual(set(rows[0]), {"model", "metric", "epoch", "mean", "seed_std"})
        expected = {
            "pretrain/loss": ([6, 5, 4], [2, 2, 2]),
            "pretrain/task": ([4, 3.5, 3], [1, 1.5, 2]),
            "pretrain/velocity": ([2, 1.5, 1], [1, 0.5, 0]),
        }
        pretraining = [row for row in rows if row["metric"].startswith("pretrain/")]
        self.assertEqual(len(pretraining), 9)
        self.assertEqual({row["model"] for row in pretraining}, {"LSNO"})
        for metric, (means, deviations) in expected.items():
            selected = [row for row in pretraining if row["metric"] == metric]
            self.assertEqual([int(row["epoch"]) for row in selected], [0, 1, 2])
            np.testing.assert_array_equal(
                [float(row["mean"]) for row in selected], means
            )
            np.testing.assert_array_equal(
                [float(row["seed_std"]) for row in selected], deviations
            )
        joint = [
            row
            for row in rows
            if row["model"] == "FNO" and row["metric"] == "train/task_per_step"
        ]
        self.assertEqual([int(row["epoch"]) for row in joint], [0, 1])
        np.testing.assert_array_equal([float(row["mean"]) for row in joint], [3, 4])
        with Image.open(self.output / "pretraining.png") as image:
            self.assertEqual(image.format, "PNG")
            self.assertGreater(np.ptp(np.asarray(image.convert("RGB"))), 0)
        self.assertTrue((self.output / "loss.png").is_file())

    def test_enabled_pretraining_without_stage_logs_is_rejected_before_publication(
        self,
    ):
        """This test aims to verify that seed aggregation requires logs for enabled LSNO pretraining.

        Test ID: PSR02
        Given: Both LSNO configurations enable pretraining, but seed 29 has no stage CSV.
        When: Aggregate their otherwise complete model reports.
        Expect: A diagnostic ValueError before the aggregate output directory exists.
        Why: Missing repetition diagnostics must not silently remove an enabled stage from comparisons.
        """
        pretraining_file(self.reports, 29).unlink()
        self.assert_aggregate_rejected()

    def test_partial_diagnostic_epochs_are_rejected_before_publication(self):
        """This test aims to verify that each pretraining diagnostic has the same complete stage epoch axis.

        Test ID: PSR03
        Given: Seed 29 records all loss/task epochs but omits velocity at epoch one.
        When: Aggregate the two declared pretraining runs.
        Expect: A diagnostic ValueError before writing any aggregate file.
        Why: Independently dropping a diagnostic epoch would produce means from different training states.
        """
        rows = pretraining_rows(29)
        rows[1]["pretrain/velocity"] = ""
        write_csv(pretraining_file(self.reports, 29), rows)
        self.assert_aggregate_rejected()

    def test_pretraining_epoch_mismatch_between_seeds_is_rejected_before_publication(
        self,
    ):
        """This test aims to verify that pretraining seed curves require exactly matching stage epochs.

        Test ID: PSR04
        Given: Complete three-diagnostic axes zero/one/two for seed 17 and zero/one for seed 29.
        When: Aggregate the two enabled LSNO pretraining stages.
        Expect: A stage epoch ValueError before any aggregate output is created.
        Why: Missing seed epochs must not be interpolated or pooled into a changing seed population.
        """
        write_csv(pretraining_file(self.reports, 29), pretraining_rows(29)[:2])
        self.assert_aggregate_rejected()

    def test_resumed_pretraining_logs_replace_the_previous_epoch_tail(self):
        """This test aims to verify that seed aggregation uses resumed pretraining values for replayed epochs.

        Test ID: PSR05
        Given: Seed 29 resumes at epoch one with new loss/task/velocity values for epochs one and two.
        When: Aggregate after reading both numeric logger versions of that stage.
        Expect: Epoch zero survives while all resumed means and population SDs use the replacement tail.
        Why: Interrupted stage logs must not retain stale diagnostics or double-count a repeated epoch.
        """
        write_csv(
            pretraining_file(self.reports, 29, version=1),
            [
                {
                    "epoch": 1,
                    "pretrain/loss": 17,
                    "pretrain/task": 12,
                    "pretrain/velocity": 5,
                },
                {
                    "epoch": 2,
                    "pretrain/loss": 16,
                    "pretrain/task": 13,
                    "pretrain/velocity": 3,
                },
            ],
        )
        aggregate_seed_reports(self.reports, self.output)
        rows = read_rows(self.output / "loss_curves.csv")
        expected = {
            "pretrain/loss": ([6, 10, 9], [2, 7, 7]),
            "pretrain/task": ([4, 7, 7], [1, 5, 6]),
            "pretrain/velocity": ([2, 3, 2], [1, 2, 1]),
        }
        for metric, (means, deviations) in expected.items():
            selected = [
                row
                for row in rows
                if row["model"] == "LSNO" and row["metric"] == metric
            ]
            self.assertEqual([int(row["epoch"]) for row in selected], [0, 1, 2])
            np.testing.assert_array_equal(
                [float(row["mean"]) for row in selected], means
            )
            np.testing.assert_array_equal(
                [float(row["seed_std"]) for row in selected], deviations
            )

    def test_disabled_pretraining_with_unexpected_stage_logs_is_rejected(self):
        """This test aims to verify that seed aggregation rejects stage logs excluded by saved configurations.

        Test ID: PSR06
        Given: Both LSNO configurations disable pretraining while complete pretraining CSVs remain present.
        When: Aggregate their saved reports.
        Expect: A pretraining ValueError before any output directory is created.
        Why: A diagnostic directory cannot silently override the declared experiment stage selection.
        """
        for seed in self.reports:
            path = model_directory(self.reports, seed, "LSNO") / "config.json"
            config = json.loads(path.read_text())
            config["pretraining"]["enabled"] = False
            write_json(path, config)
        self.assert_aggregate_rejected()


if __name__ == "__main__":
    unittest.main()
