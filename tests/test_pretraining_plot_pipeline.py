"""Check Well campaign diagnostics and protection of the new aggregate image."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from operatorbench.inference.seed_reports import aggregate_seed_reports

from test_pretraining_seed_reports import (
    model_directory,
    pretraining_file,
    pretraining_rows,
    read_rows,
)
from test_report_output_paths import tree_snapshot
from test_seed_reports import report_fixture, write_csv, write_json
from test_train_well_script import train_well


class PretrainingPlotPipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="pretraining-plot-pipeline-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reports = report_fixture(self.root)
        for seed in self.reports:
            directory = model_directory(self.reports, seed, "LSNO")
            settings = json.loads((directory / "config.json").read_text())
            settings["pretraining"] = {"enabled": True, "epochs": 3}
            write_json(directory / "config.json", settings)
            write_csv(pretraining_file(self.reports, seed), pretraining_rows(seed))

    def test_well_campaign_includes_pretraining_curves_only_for_lsno(self):
        """This test aims to verify that the Well driver compares all recorded stage diagnostics.

        Test ID: PCP01
        Given: One seed's complete FNO/SNO/LSNO runs with two joint epochs and three LSNO transport epochs.
        When: Generate campaign loss curves using the real Well driver and figure writers.
        Expect: Nine LSNO pretraining CSV rows match the saved values, no other model gains stage rows,
        and distinct joint and pretraining figures decode successfully.
        Why: Per-seed campaign comparisons must expose the same diagnostics as individual and seed-aggregate reports.
        """
        runs = []
        for label in ("FNO", "SNO", "LSNO"):
            directory = model_directory(self.reports, 17, label)
            settings = json.loads((directory / "config.json").read_text())
            runs.append((settings, directory, None))
        output = self.root / "campaign-plots"
        train_well._comparison_losses(runs, output)
        rows = read_rows(output / "loss_curves.csv")
        self.assertEqual(set(rows[0]), {"model", "metric", "epoch", "value"})
        selected = [row for row in rows if row["metric"].startswith("pretrain/")]
        self.assertEqual(len(selected), 9)
        self.assertEqual({row["model"] for row in selected}, {"LSNO"})
        for expected in pretraining_rows(17):
            for metric in ("pretrain/loss", "pretrain/task", "pretrain/velocity"):
                match = [
                    row
                    for row in selected
                    if row["metric"] == metric
                    and int(row["epoch"]) == expected["epoch"]
                ]
                self.assertEqual(
                    [float(row["value"]) for row in match], [expected[metric]]
                )
        for name in ("loss.png", "pretraining.png"):
            with Image.open(output / name) as image:
                self.assertEqual(image.format, "PNG")
                self.assertGreater(np.ptp(np.asarray(image.convert("RGB"))), 0)

    def test_aggregate_pretraining_image_alias_is_rejected_before_publication(self):
        """This test aims to verify that the new pretraining image cannot redirect aggregate output to raw data.

        Test ID: PCP02
        Given: Complete enabled-stage reports and aggregate pretraining.png symlinked to a native HDF5 shard.
        When: Aggregate both seeds using the normal report writer.
        Expect: ValueError before any report is published, with exact source bytes and directory entries unchanged.
        Why: Every new diagnostic artifact must obey the existing output-path protections.
        """
        output = self.root / "aggregate"
        output.mkdir()
        raw = next((self.root / "raw").rglob("*.h5"))
        (output / "pretraining.png").symlink_to(raw)
        before = tree_snapshot(self.root)
        with self.assertRaises(ValueError):
            aggregate_seed_reports(self.reports, output)
        self.assertEqual(tree_snapshot(self.root), before)


if __name__ == "__main__":
    unittest.main()
