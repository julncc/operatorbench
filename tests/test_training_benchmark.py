"""Check independent timing arithmetic and isolated benchmark artifact destinations."""

import argparse
import importlib.util
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "benchmark_well_training.py"
SCRIPT_SPEC = importlib.util.spec_from_file_location(
    "benchmark_well_training_example", SCRIPT
)
benchmark = importlib.util.module_from_spec(SCRIPT_SPEC)
sys.modules[SCRIPT_SPEC.name] = benchmark
SCRIPT_SPEC.loader.exec_module(benchmark)


def rank_report(rank, windows, elapsed_s):
    """Declare measured counts and clocks without deriving them from the benchmark."""
    return {
        "rank": rank,
        "elapsed_s": elapsed_s,
        "windows": windows,
        "steps": [
            {
                "wait_ms": 2.0,
                "transfer_host_ms": 1.0,
                "train_host_ms": 3.0,
                "transfer_device_ms": None,
                "train_device_ms": None,
            },
            {
                "wait_ms": 8.0,
                "transfer_host_ms": 3.0,
                "train_host_ms": 5.0,
                "transfer_device_ms": None,
                "train_device_ms": None,
            },
        ],
        "peak_allocated_bytes": 0,
        "peak_reserved_bytes": 0,
    }


def snapshot(root):
    """Read names, exact bytes and link destinations without following tree aliases."""
    result = {}
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root))
        if path.is_symlink():
            result[relative] = ("link", os.readlink(path))
        elif path.is_file():
            result[relative] = ("file", path.read_bytes())
        elif path.is_dir():
            result[relative] = ("directory",)
    return result


class BenchmarkArithmeticTests(unittest.TestCase):
    def test_trial_parser_preserves_workers_and_per_rank_batch(self):
        """This test aims to verify that parse_trial preserves declared worker and batch counts.

        Test ID: BMT01
        Given: Trial declarations 4:8, 1:8, 1:16 and 0:8.
        When: Parse each workers:batch declaration.
        Expect: Exact integer tuples including the supported zero-worker case.
        Why: The benchmark must vary only the requested loader and batch settings.
        """
        for text, expected in (
            ("4:8", (4, 8)),
            ("1:8", (1, 8)),
            ("1:16", (1, 16)),
            ("0:8", (0, 8)),
        ):
            with self.subTest(text=text):
                self.assertEqual(benchmark.parse_trial(text), expected)

    def test_trial_parser_rejects_malformed_or_out_of_range_counts(self):
        """This test aims to verify that parse_trial rejects unusable trial declarations.

        Test ID: BMT02
        Given: Negative workers, nonpositive batches, missing components and noninteger counts.
        When: Parse each malformed workers:batch declaration.
        Expect: An argparse.ArgumentTypeError for every declaration.
        Why: Invalid trial settings must fail before loading data or starting distributed processes.
        """
        for text in (
            "-1:8",
            "1:0",
            "1:-2",
            "1",
            "1:8:2",
            "1.0:8",
            "one:8",
            "1:",
            ":8",
        ):
            with self.subTest(text=text), self.assertRaises(argparse.ArgumentTypeError):
                benchmark.parse_trial(text)

    def test_statistics_uses_known_linear_percentile(self):
        """This test aims to verify that _statistics reports independently known timing summaries.

        Test ID: BMT03
        Given: Five observed latencies of 1, 3, 5, 7 and 9 milliseconds.
        When: Summarize the observations.
        Expect: Mean and median 5, linearly interpolated p95 8.6 and maximum 9.
        Why: An average alone hides the intermittent stalls this benchmark is intended to measure.
        """
        statistics = benchmark._statistics([1.0, 3.0, 5.0, 7.0, 9.0])
        self.assertAlmostEqual(statistics["mean"], 5.0)
        self.assertAlmostEqual(statistics["median"], 5.0)
        self.assertAlmostEqual(statistics["p95"], 8.6)
        self.assertAlmostEqual(statistics["max"], 9.0)

    def test_statistics_rejects_empty_observations(self):
        """This test aims to verify that _statistics rejects an absent measured interval.

        Test ID: BMT04
        Given: An empty list of timing observations.
        When: Request latency statistics.
        Expect: A ValueError rather than empty-sample NaNs or invented zero timings.
        Why: A trial with no measured work cannot provide a valid throughput comparison.
        """
        with self.assertRaises(ValueError):
            benchmark._statistics([])

    def test_statistics_rejects_nonfinite_observations(self):
        """This test aims to verify that _statistics rejects nonfinite measured latencies.

        Test ID: BMT05
        Given: A timing series containing NaN, positive infinity or negative infinity.
        When: Summarize each series.
        Expect: A ValueError for each nonfinite observation.
        Why: A nonfinite clock value must not silently poison exported benchmark comparisons.
        """
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                benchmark._statistics([1.0, value])

    def test_statistics_rejects_negative_observations(self):
        """This test aims to verify that _statistics rejects a negative measured duration.

        Test ID: BMT06
        Given: A timing series containing negative one millisecond.
        When: Summarize the observations.
        Expect: A ValueError rather than a physically impossible latency statistic.
        Why: Negative elapsed times indicate malformed measurements or clock bookkeeping errors.
        """
        with self.assertRaises(ValueError):
            benchmark._statistics([1.0, -1.0])

    def test_global_throughput_uses_actual_counts_and_slowest_rank(self):
        """This test aims to verify that summarize_trial uses distributed wall time and actual windows.

        Test ID: BMT07
        Given: Rank zero measures 24 windows in three seconds and rank one 16 in five seconds.
        When: Summarize the two rank reports.
        Expect: Forty total windows, five elapsed seconds and eight windows per second.
        Why: Summing rank times or assuming full batches would misstate end-to-end distributed throughput.
        """
        reports = [rank_report(0, 24, 3.0), rank_report(1, 16, 5.0)]
        summary = benchmark.summarize_trial(reports)
        self.assertEqual(summary["total_windows"], 40)
        self.assertEqual(summary["elapsed_s"], 5.0)
        self.assertEqual(summary["windows_per_second"], 8.0)
        self.assertEqual(len(summary["ranks"]), 2)


class BatchProfilerTests(unittest.TestCase):
    def test_cpu_scopes_preserve_independently_declared_wall_durations(self):
        """This test aims to verify that BatchProfiler records complete CPU scopes without CUDA events.

        Test ID: BMT14
        Given: CPU fetch, transfer and update scopes with clocks defining two, three and five milliseconds.
        When: Start and stop each active scope and consume the batch timings.
        Expect: Exact host intervals, absent device events and no residual completed scopes.
        Why: CPU trials must use observed wall time without reporting invented GPU timings.
        """
        profiler = benchmark.BatchProfiler()
        profiler.active = True
        actions = (
            "[_TrainingEpochLoop].train_dataloader_next",
            "[Strategy]DDPStrategy.batch_to_device",
            "run_training_batch",
        )
        with (
            patch.object(
                benchmark,
                "perf_counter",
                side_effect=(1.0, 1.002, 2.0, 2.003, 3.0, 3.005),
            ),
            patch.object(
                benchmark.torch.cuda,
                "Event",
                side_effect=AssertionError("CPU timing must not allocate CUDA events"),
            ),
        ):
            for action in actions:
                profiler.start(action)
                profiler.stop(action)
            timings = profiler.take_batch()
        for phase, duration in (("wait", 2.0), ("transfer", 3.0), ("train", 5.0)):
            with self.subTest(phase=phase):
                elapsed, start, end = timings[phase]
                self.assertAlmostEqual(elapsed, duration)
                self.assertIsNone(start)
                self.assertIsNone(end)
        self.assertEqual(profiler.finished, {})

    def test_inactive_profiler_excludes_warmup_scopes(self):
        """This test aims to verify that inactive BatchProfiler scopes contribute no measurements.

        Test ID: BMT15
        Given: A fresh inactive profiler and a complete training update scope.
        When: Start and stop the scope while the clock deliberately raises if consulted.
        Expect: No pending or completed scope and no clock read.
        Why: Warmup work must not enter measured batch latency statistics.
        """
        profiler = benchmark.BatchProfiler()
        with patch.object(
            benchmark,
            "perf_counter",
            side_effect=AssertionError("warmup must not be timed"),
        ):
            profiler.start("run_training_batch")
            profiler.stop("run_training_batch")
        self.assertEqual(profiler.pending, {})
        self.assertEqual(profiler.finished, {})

    def test_missing_scope_rejects_incomplete_batch_measurement(self):
        """This test aims to verify that BatchProfiler refuses an incomplete measured batch.

        Test ID: BMT16
        Given: An active profiler with only a completed training update and no fetch or transfer scopes.
        When: Request the completed batch timings.
        Expect: A RuntimeError identifies the incomplete profiling scopes.
        Why: Changes in Lightning scope names must fail visibly instead of fabricating zero loader wait.
        """
        profiler = benchmark.BatchProfiler()
        profiler.active = True
        with patch.object(benchmark, "perf_counter", side_effect=(1.0, 1.001)):
            profiler.start("run_training_batch")
            profiler.stop("run_training_batch")
        with self.assertRaisesRegex(RuntimeError, "scopes"):
            profiler.take_batch()

    def test_duplicate_phase_rejects_ambiguous_batch_measurement(self):
        """This test aims to verify that BatchProfiler rejects repeated update scopes for one batch.

        Test ID: BMT17
        Given: An active profiler with one completed training update and a second update before consumption.
        When: Stop the second update scope.
        Expect: A RuntimeError identifying multiple train scopes.
        Why: Overwriting an earlier scope would silently undercount the batch's measured host work.
        """
        profiler = benchmark.BatchProfiler()
        profiler.active = True
        with patch.object(benchmark, "perf_counter", side_effect=(1.0, 1.001, 2.0, 2.002)):
            profiler.start("run_training_batch")
            profiler.stop("run_training_batch")
            profiler.start("run_training_batch")
            with self.assertRaisesRegex(RuntimeError, "multiple train scopes"):
                profiler.stop("run_training_batch")

    def test_device_events_are_drained_only_after_measurement_boundary(self):
        """This test aims to verify that GPU timing drains events after the measured interval without per-batch synchronization.

        Test ID: BMT18
        Given: Two callback-driven batches, mocked CUDA stream events with known transfer/update intervals and an event reader that rejects undrained work.
        When: Measure both complete batches and request the rank report.
        Expect: Only beginning/end synchronization, no early event reads and reported intervals 2.5/7.5 and 3.5/9.5 milliseconds.
        Why: Per-batch synchronization would distort throughput, while reading incomplete events would invalidate device timings.
        """
        state = {"drained": True, "reads": 0}
        ticks = iter((0.0, 2.5, 10.0, 17.5, 20.0, 23.5, 30.0, 39.5))
        stream = object()
        recorded_streams = []

        class Event:
            def __init__(self, *, enable_timing):
                if not enable_timing:
                    raise AssertionError("timing events must have timing enabled")

            def record(self, selected_stream):
                recorded_streams.append(selected_stream)
                self.tick = next(ticks)
                state["drained"] = False

            def elapsed_time(self, end):
                if not state["drained"]:
                    raise AssertionError("event timing read before boundary drain")
                state["reads"] += 1
                return end.tick - self.tick

        def synchronize(device):
            state["drained"] = True

        profiler = benchmark.BatchProfiler()
        measurement = benchmark.Measurement(profiler, warmup=0, steps=2)
        trainer = SimpleNamespace(
            strategy=SimpleNamespace(barrier=lambda name: None),
            train_dataloader=SimpleNamespace(
                sampler=(0, 1, 2, 3),
                dataset=SimpleNamespace(starts=(0, 1)),
            ),
            current_epoch=0,
        )
        module = SimpleNamespace(device=benchmark.torch.device("cuda:0"))
        batch = (SimpleNamespace(shape=(2,)),)
        actions = (
            "[_TrainingEpochLoop].train_dataloader_next",
            "[Strategy]DDPStrategy.batch_to_device",
            "run_training_batch",
        )
        with (
            patch.object(benchmark, "perf_counter", side_effect=range(100)),
            patch.object(benchmark.torch.cuda, "Event", Event),
            patch.object(benchmark.torch.cuda, "current_stream", return_value=stream),
            patch.object(benchmark.torch.cuda, "synchronize", side_effect=synchronize) as drain,
            patch.object(benchmark.torch.cuda, "reset_peak_memory_stats"),
            patch.object(benchmark.torch.cuda, "max_memory_allocated", return_value=512),
            patch.object(benchmark.torch.cuda, "max_memory_reserved", return_value=1024),
        ):
            measurement.on_train_start(trainer, module)
            measurement.on_train_epoch_start(trainer, module)
            for batch_index in range(2):
                for action in actions:
                    profiler.start(action)
                    profiler.stop(action)
                measurement.on_train_batch_end(trainer, module, None, batch, batch_index)
                self.assertEqual(state["reads"], 0)
                self.assertEqual(drain.call_count, 1 if batch_index == 0 else 2)
            report = measurement.report(rank=0)
            self.assertEqual(drain.call_count, 2)
        self.assertEqual(recorded_streams, [stream] * 8)
        self.assertEqual(state["reads"], 4)
        self.assertEqual(
            [row["transfer_device_ms"] for row in report["steps"]], [2.5, 3.5]
        )
        self.assertEqual(
            [row["train_device_ms"] for row in report["steps"]], [7.5, 9.5]
        )


class BenchmarkOutputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="training-benchmark-paths-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / "saved-run"
        self.run.mkdir()
        (self.run / "checkpoint.ckpt").write_bytes(b"original trained weights")
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.marker = self.raw / "native.h5"
        self.marker.write_bytes(b"original native trajectory")
        self.second_raw = self.root / "other-raw"
        self.second_raw.mkdir()
        self.settings = {
            "data": {
                "cases": [
                    {
                        "name": name,
                        "source": {
                            "kind": "external",
                            "provider": "the_well",
                            "data_path": str(raw),
                        },
                    }
                    for name, raw in (
                        ("selected", self.raw),
                        ("other", self.second_raw),
                    )
                ]
            }
        }

    def test_separate_output_is_validated_without_creating_artifacts(self):
        """This test aims to verify that benchmark_output accepts a separate uncreated output tree.

        Test ID: BMT08
        Given: Ordinary saved-run and raw-data directories with a new sibling benchmark destination.
        When: Validate the benchmark destination.
        Expect: Its absolute Path is returned and the complete existing tree is unchanged.
        Why: Read-only benchmark validation must not alter either experiment state or source data.
        """
        output = self.root / "benchmarks"
        before = snapshot(self.root)
        checked = benchmark.benchmark_output(output, self.run, self.settings)
        self.assertEqual(checked, output)
        self.assertEqual(snapshot(self.root), before)

    def test_output_cannot_overlap_saved_run_in_either_direction(self):
        """This test aims to verify that benchmark_output excludes saved-run ancestors and descendants.

        Test ID: BMT09
        Given: Destinations equal to, nested below or containing the existing saved run.
        When: Validate each benchmark destination.
        Expect: A ValueError and unchanged saved-run and raw-data bytes.
        Why: Profiling must not overwrite checkpoints or publish its files inside a training run.
        """
        before = snapshot(self.root)
        for output in (self.run, self.run / "benchmark", self.root):
            with self.subTest(output=output), self.assertRaises(ValueError):
                benchmark.benchmark_output(output, self.run, self.settings)
            self.assertEqual(snapshot(self.root), before)

    def test_output_excludes_every_declared_raw_collection(self):
        """This test aims to verify that benchmark_output protects every configured raw collection.

        Test ID: BMT10
        Given: Two declared Well sources and destinations inside each raw collection.
        When: Validate the destinations while the first source is the selected case.
        Expect: Both destinations are rejected with the entire tree unchanged.
        Why: Protecting only the selected source could allow a benchmark to write into another dataset.
        """
        before = snapshot(self.root)
        for raw in (self.raw, self.second_raw):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                benchmark.benchmark_output(raw / "benchmark", self.run, self.settings)
            self.assertEqual(snapshot(self.root), before)

    def test_output_cannot_contain_a_declared_raw_collection(self):
        """This test aims to verify that benchmark_output excludes an ancestor of raw data.

        Test ID: BMT11
        Given: A raw collection below a prospective benchmark root and a separate saved run.
        When: Validate the prospective benchmark root.
        Expect: A ValueError and unchanged raw-data membership and bytes.
        Why: Recursive benchmark publication must not take ownership of a tree already containing inputs.
        """
        output = self.root / "containing-output"
        nested_raw = output / "raw"
        nested_raw.mkdir(parents=True)
        (nested_raw / "native.h5").write_bytes(b"nested original trajectory")
        settings = {
            "data": {
                "cases": [
                    {
                        "source": {
                            "kind": "external",
                            "provider": "the_well",
                            "data_path": str(nested_raw),
                        }
                    }
                ]
            }
        }
        before = snapshot(self.root)
        with self.assertRaises(ValueError):
            benchmark.benchmark_output(output, self.run, settings)
        self.assertEqual(snapshot(self.root), before)

    def test_output_rejects_nested_symbolic_link_artifact(self):
        """This test aims to verify that benchmark_output rejects a nested artifact alias.

        Test ID: BMT12
        Given: A benchmark output tree whose nested report filename links to native input bytes.
        When: Validate the whole benchmark output tree.
        Expect: A ValueError before any path or source bytes change.
        Why: Checking only the destination root would miss report leaves that redirect future writes.
        """
        output = self.root / "benchmarks"
        nested = output / "trial-4-8"
        nested.mkdir(parents=True)
        (nested / "rank-0.json").symlink_to(self.marker)
        before = snapshot(self.root)
        with self.assertRaises(ValueError):
            benchmark.benchmark_output(output, self.run, self.settings)
        self.assertEqual(snapshot(self.root), before)

    def test_output_rejects_nested_hardlinked_artifact(self):
        """This test aims to verify that benchmark_output rejects a multiply linked report file.

        Test ID: BMT13
        Given: A nested benchmark report hardlinked to the native input file.
        When: Validate the output tree.
        Expect: A ValueError with both links retaining the original source bytes.
        Why: Ordinary path resolution cannot detect that a report and raw file share an inode.
        """
        output = self.root / "benchmarks"
        nested = output / "trial-1-16"
        nested.mkdir(parents=True)
        os.link(self.marker, nested / "rank-0.json")
        before = snapshot(self.root)
        with self.assertRaises(ValueError):
            benchmark.benchmark_output(output, self.run, self.settings)
        self.assertEqual(snapshot(self.root), before)


if __name__ == "__main__":
    unittest.main()
