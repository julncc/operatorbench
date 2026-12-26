"""Exercise timing against native HDF5 training and real benchmark subprocesses."""

import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from datum.sources.well import WellCollection
from operatorbench.experiments.experiment_config import load_experiment
from operatorbench.experiments.run_data import _fit_normalization

from test_training_benchmark import SCRIPT, benchmark, snapshot
from test_well_pretraining import DATASETS, native_case, run_config


def saved_run(root, dataset):
    """Write real native metadata and scales without requiring earlier training."""
    root.mkdir(parents=True)
    case = native_case(root / "case", dataset, count=3)
    settings = load_experiment(run_config(root, case))
    settings["training"]["window_stride"] = 1
    settings["training"]["rollout_steps"] = 1
    directory = root / "saved-run"
    directory.mkdir()
    for name, value in (
        ("config", settings), ("data", case.snapshot),
        ("normalization", _fit_normalization(settings, case)),
    ):
        (directory / f"{name}.json").write_text(json.dumps(value))
    return directory


def cli_run(run, output, *options):
    """Bound a real process tree, including spawned Lightning workers."""
    command = [
        sys.executable, "-B", str(SCRIPT), "--run-dir", str(run),
        "--output-dir", str(output), "--accelerator", "cpu", *options,
    ]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, start_new_session=True,
    )
    try:
        text, _ = process.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise
    if process.returncode:
        raise AssertionError(f"benchmark exited {process.returncode}:\n{text}")
    return text


class NativeBenchmarkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="native-training-benchmark-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_real_native_training_excludes_warmup_and_preserves_inputs(self):
        """This test aims to verify that the benchmark measures native training without mutating its inputs.

        Test ID: BMP01
        Given: Both native datasets with three training trajectories, three starts each, batch two and one warmup update.
        When: Measure six real LSNO updates while recording every Well read and reusing saved normalization.
        Expect: Eleven measured windows across two epochs, six finite timing rows, train-only reads, matching CSV/JSON,
        and unchanged raw files and saved-run bytes with no training checkpoints or plots.
        Why: Real model execution must validate timing scope, partial batches, stage isolation and source safety together.
        """
        for dataset in DATASETS:
            with self.subTest(dataset=dataset):
                run = saved_run(self.root / dataset, dataset)
                raw = run.parent / "case" / "raw"
                before = snapshot(run), snapshot(raw)
                reads = []
                original = WellCollection.read

                def read(collection, identity):
                    reads.append(collection._locations[identity][0].split)
                    return original(collection, identity)

                output = self.root / f"{dataset}-timings"
                args = SimpleNamespace(
                    run_dir=run, output_dir=output, single_trial="0:2",
                    warmup=1, steps=6, devices=1, accelerator="cpu",
                )
                with (
                    patch.object(WellCollection, "read", read),
                    patch("operatorbench.experiments.run_data._fit_normalization", side_effect=AssertionError("do not refit scales")),
                ):
                    benchmark._run_trial(args)
                report = json.loads((output / "rank-0.json").read_text())
                self.assertEqual(report["windows"], 11)
                self.assertEqual(len(report["steps"]), 6)
                self.assertEqual([row["epoch"] for row in report["steps"]], [0, 0, 0, 0, 1, 1])
                self.assertEqual(set(reads), {"train"})
                self.assertGreater(sum(row["trajectory_switches"] for row in report["steps"]), 1)
                self.assertGreater(report["elapsed_s"], 0)
                self.assertIsNone(report["peak_allocated_bytes"])
                for row in report["steps"]:
                    for key in ("wait_ms", "transfer_host_ms", "train_host_ms"):
                        self.assertGreaterEqual(row[key], 0)
                    self.assertIsNone(row["transfer_device_ms"])
                    self.assertIsNone(row["train_device_ms"])
                with (output / "rank-0.csv").open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([int(row["windows"]) for row in rows], [2, 2, 2, 1, 2, 2])
                self.assertEqual((snapshot(run), snapshot(raw)), before)
                self.assertEqual(
                    {path.name for path in output.iterdir()},
                    {"rank-0.csv", "rank-0.json", "settings.json"},
                )

    def test_zero_warmup_times_the_first_native_batch(self):
        """This test aims to verify that zero warmup captures the first fetch and update.

        Test ID: BMP02
        Given: A saved Helmholtz case and zero warmup updates with batch two.
        When: Measure two actual native LSNO training updates.
        Expect: Exactly four windows and two complete first-epoch rows starting at batch zero.
        Why: Optional warmup must not omit the first fetch or fabricate a missing timing scope.
        """
        run = saved_run(self.root / "case", "helmholtz_staircase")
        output = self.root / "timings"
        benchmark._run_trial(SimpleNamespace(
            run_dir=run, output_dir=output, single_trial="0:2", warmup=0,
            steps=2, devices=1, accelerator="cpu",
        ))
        report = json.loads((output / "rank-0.json").read_text())
        self.assertEqual(report["windows"], 4)
        self.assertEqual([row["batch"] for row in report["steps"]], [0, 1])

    def test_cli_launches_isolated_trials_and_aggregates_their_counts(self):
        """This test aims to verify that the public CLI launches and summarizes separate real training trials.

        Test ID: BMP03
        Given: A saved Helmholtz case and trials 0:2 and 0:3 with one warmup and three measured updates.
        When: Run the actual script in a new subprocess using one CPU device.
        Expect: Separate rank reports and settings yield six and nine measured windows, matching throughput summaries,
        with their requested per-rank batches and the same seed and no changed source or saved-run bytes.
        Why: Unit timing arithmetic alone cannot establish orchestration, argument forwarding or fresh-process execution.
        """
        run = saved_run(self.root / "case", "helmholtz_staircase")
        before = snapshot(run), snapshot(run.parent / "case" / "raw")
        output = self.root / "sweep"
        cli_run(run, output, "--devices", "1", "--warmup", "1", "--steps", "3", "--trials", "0:2", "0:3")
        summaries = json.loads((output / "summary.json").read_text())
        self.assertEqual([summary["total_windows"] for summary in summaries], [6, 9])
        for summary, batch in zip(summaries, (2, 3)):
            self.assertEqual(summary["global_batch"], batch)
            trial = output / f"repeat-0-workers-0-batch-{batch}"
            settings = json.loads((trial / "settings.json").read_text())
            self.assertEqual(settings["training"]["batch_size"], batch)
            self.assertEqual(settings["run"]["seed"], 17)
            self.assertAlmostEqual(summary["windows_per_second"], summary["total_windows"] / summary["elapsed_s"])
        self.assertEqual((snapshot(run), snapshot(run.parent / "case" / "raw")), before)

    def test_spawned_loader_produces_complete_benchmark_rows(self):
        """This test aims to verify that the benchmark retains working spawned native data loading.

        Test ID: BMP04
        Given: A saved Helmholtz case and one spawn worker with batch two.
        When: Run the actual CLI for one warmup and three measured CPU updates.
        Expect: Six measured windows with three complete timing rows and explicit spawn in the saved settings.
        Why: The proposed worker comparison must exercise actual HDF5 worker processes, not only serial fixtures.
        """
        run = saved_run(self.root / "case", "helmholtz_staircase")
        output = self.root / "spawn"
        cli_run(run, output, "--devices", "1", "--warmup", "1", "--steps", "3", "--trials", "1:2")
        trial = output / "repeat-0-workers-1-batch-2"
        report = json.loads((trial / "rank-0.json").read_text())
        settings = json.loads((trial / "settings.json").read_text())
        self.assertEqual(report["windows"], 6)
        self.assertEqual(len(report["steps"]), 3)
        self.assertEqual(settings["execution"]["multiprocessing_context"], "spawn")

    def test_distributed_cli_writes_both_rank_reports(self):
        """This test aims to verify that the benchmark launches distributed workers and includes every rank.

        Test ID: BMP05
        Given: A saved Helmholtz case and two CPU ranks, batch two and padded five-window rank assignments.
        When: Run the real DDP CLI with one warmup and three measured updates.
        Expect: Both rank reports contain three rows and five windows, yielding ten global windows and global batch four.
        Why: A single-rank smoke test cannot validate DDP relaunch arguments or slowest-rank throughput aggregation.
        """
        run = saved_run(self.root / "case", "helmholtz_staircase")
        output = self.root / "distributed"
        cli_run(run, output, "--devices", "2", "--warmup", "1", "--steps", "3", "--trials", "0:2")
        summary = json.loads((output / "summary.json").read_text())[0]
        self.assertEqual(summary["total_windows"], 10)
        self.assertEqual(summary["global_batch"], 4)
        self.assertEqual([rank["rank"] for rank in summary["ranks"]], [0, 1])
        for rank in (0, 1):
            report = json.loads((output / "repeat-0-workers-0-batch-2" / f"rank-{rank}.json").read_text())
            self.assertEqual(report["windows"], 5)
            self.assertEqual(len(report["steps"]), 3)


if __name__ == "__main__":
    unittest.main()
