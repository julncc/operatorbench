"""Compare real training throughput with isolated, disposable model updates.

Read a saved single-model run's config, membership and training-only scales.
Fresh identical seeded models train with workers:batch settings 4:8, 1:8 and
1:16. Warmup, source setup, validation, checkpointing and plotting are excluded.
Every trial runs in fresh processes; source files and saved runs are read only.

CPU wall time measures loader waiting and host-side training/transfer scopes.
CUDA events measure transfer and update stream elapsed time, including launch
gaps and communication dependencies, not kernel-only compute. These intervals
can overlap and must not be added as a breakdown of total time. Events are
drained at the measurement boundary, without adding per-batch synchronization.
OS file caches are not flushed; use repeats to inspect trial-order effects.
All trials use spawn and persistent workers, with the saved prefetch setting.
"""

import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import lightning.pytorch as pl
from lightning.pytorch.profilers import Profiler
import numpy as np
import torch

from operatorbench.experiments.experiment_config import load_experiment, selected_case
from operatorbench.experiments.run_data import _data_module, _load_case, _normalization_scale
from operatorbench.experiments.run_models import _joint_module, _model
from operatorbench.experiments.runtime import _check_coordinator_environment, _worker_environment
from operatorbench.experiments.workers import _strategy
from operatorbench.utils import atomic_output, check_output_tree


def parse_trial(value):
    """Parse one nonnegative worker count and positive per-GPU batch size."""
    try:
        workers, batch = (int(part) for part in value.split(":"))
    except (ValueError, TypeError, AttributeError) as error:
        raise argparse.ArgumentTypeError("trial must be WORKERS:BATCH, e.g. 4:8") from error
    if workers < 0 or batch < 1:
        raise argparse.ArgumentTypeError("workers must be nonnegative and batch positive")
    return workers, batch


def _statistics(values):
    """Summarize finite nonnegative timings with NumPy's linear percentile."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("timings must be a nonempty one-dimensional sequence")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("timings must be finite and nonnegative")
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def summarize_trial(rank_reports):
    """Divide all processed windows by the slowest rank's measured wall time."""
    if not rank_reports:
        raise ValueError("at least one rank report is required")
    elapsed = max(report["elapsed_s"] for report in rank_reports)
    if not np.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("measured elapsed time must be finite and positive")
    ranks = []
    for report in rank_reports:
        phases = {}
        for name in (
            "wait_ms", "transfer_host_ms", "train_host_ms",
            "transfer_device_ms", "train_device_ms",
        ):
            values = [row[name] for row in report["steps"] if row[name] is not None]
            phases[name] = _statistics(values) if values else None
        ranks.append({**{k: v for k, v in report.items() if k != "steps"}, "timings": phases})
    windows = sum(report["windows"] for report in rank_reports)
    return {
        "total_windows": windows,
        "elapsed_s": elapsed,
        "windows_per_second": windows / elapsed,
        "ranks": ranks,
    }


def benchmark_output(output, run_directory, settings):
    """Validate separate artifact destinations without creating anything."""
    run_directory = Path(run_directory).resolve()
    output = Path(output)
    resolved = output.resolve()
    if resolved.is_relative_to(run_directory) or run_directory.is_relative_to(resolved):
        raise ValueError("benchmark output must not overlap the saved run directory")
    raw_paths = [
        case["source"]["data_path"]
        for case in settings["data"]["cases"]
        if case["source"]["kind"] == "external"
    ]
    return check_output_tree(output, forbidden=raw_paths)


def _write_json(path, value):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class BatchProfiler(Profiler):
    """Time Lightning's fetch, transfer and complete automatic-update scopes."""

    def __init__(self):
        super().__init__()
        self.active = False
        self.device = None
        self.pending = {}
        self.finished = {}

    @staticmethod
    def _phase(action):
        if action.endswith(".train_dataloader_next"):
            return "wait"
        if action.startswith("[Strategy]") and action.endswith(".batch_to_device"):
            return "transfer"
        if action == "run_training_batch":
            return "train"
        return None

    def start(self, action_name):
        phase = self._phase(action_name)
        if not self.active or phase is None:
            return
        event = None
        if self.device is not None and phase != "wait":
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.device))
        self.pending[action_name] = (perf_counter(), event)

    def stop(self, action_name):
        if action_name not in self.pending:
            return
        start, first_event = self.pending.pop(action_name)
        elapsed = (perf_counter() - start) * 1000
        last_event = None
        if first_event is not None:
            last_event = torch.cuda.Event(enable_timing=True)
            last_event.record(torch.cuda.current_stream(self.device))
        phase = self._phase(action_name)
        if phase in self.finished:
            raise RuntimeError(f"multiple {phase} scopes for one measured batch")
        self.finished[phase] = (elapsed, first_event, last_event)

    def take_batch(self):
        """Require all timing scopes so version changes cannot fabricate zeros."""
        if set(self.finished) != {"wait", "transfer", "train"}:
            raise RuntimeError(
                "Lightning profiling scopes changed or a batch was prefetched before timing: "
                f"found {sorted(self.finished)}"
            )
        result = self.finished
        self.finished = {}
        return result


class Measurement(pl.Callback):
    """Arm after warmup and collect actual batch sizes and scheduled sources."""

    def __init__(self, profiler, warmup, steps):
        self.profiler = profiler
        self.warmup = warmup
        self.steps = steps
        self.completed = 0
        self.rows = []
        self.previous_source = None

    def _begin(self, trainer):
        if self.profiler.device is not None:
            torch.cuda.synchronize(self.profiler.device)
        trainer.strategy.barrier("benchmark-warmup")
        if self.profiler.device is not None:
            torch.cuda.reset_peak_memory_stats(self.profiler.device)
        self.started = perf_counter()
        self.profiler.active = True

    def on_train_start(self, trainer, pl_module):
        if pl_module.device.type == "cuda":
            self.profiler.device = pl_module.device
        if self.warmup == 0:
            self._begin(trainer)

    def on_train_epoch_start(self, trainer, pl_module):
        loader = trainer.train_dataloader
        self.order = iter(loader.sampler)
        self.window_count = len(loader.dataset.starts)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        count = batch[0].shape[0]
        indices = list(islice(self.order, count))
        if len(indices) != count:
            raise RuntimeError("benchmark sampler order does not match the training batch")
        sources = [index // self.window_count for index in indices]
        switches = 0
        for source in sources:
            switches += self.previous_source is not None and source != self.previous_source
            self.previous_source = source
        if self.profiler.active:
            self.rows.append({
                "step": len(self.rows), "epoch": trainer.current_epoch,
                "batch": batch_idx, "windows": count,
                "trajectory_indices": ";".join(str(i) for i in dict.fromkeys(sources)),
                "trajectory_switches": switches,
                "since_start_ms": (perf_counter() - self.started) * 1000,
                "scopes": self.profiler.take_batch(),
            })
        self.completed += 1
        if self.completed == self.warmup and self.warmup:
            self._begin(trainer)
        if len(self.rows) == self.steps:
            if self.profiler.device is not None:
                torch.cuda.synchronize(self.profiler.device)
            self.elapsed = perf_counter() - self.started
            self.profiler.active = False

    def report(self, rank):
        """Drain completed CUDA events after the final boundary synchronization."""
        if len(self.rows) != self.steps:
            raise RuntimeError(f"expected {self.steps} measured batches, got {len(self.rows)}")
        rows = []
        for row in self.rows:
            row = dict(row)
            scopes = row.pop("scopes")
            row["wait_ms"] = scopes["wait"][0]
            for phase in ("transfer", "train"):
                elapsed, start, end = scopes[phase]
                row[f"{phase}_host_ms"] = elapsed
                row[f"{phase}_device_ms"] = None if start is None else start.elapsed_time(end)
            rows.append(row)
        device = self.profiler.device
        return {
            "rank": rank, "elapsed_s": self.elapsed,
            "windows": sum(row["windows"] for row in rows), "steps": rows,
            "distinct_trajectories": len({
                identity for row in rows for identity in row["trajectory_indices"].split(";")
            }),
            "peak_allocated_bytes": None if device is None else torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": None if device is None else torch.cuda.max_memory_reserved(device),
        }


def _run_trial(args):
    settings = load_experiment(args.run_dir / "config.json")
    output = benchmark_output(args.output_dir, args.run_dir, settings)
    if selected_case(settings).source.kind != "external":
        raise ValueError("this benchmark requires a saved external Well run")
    workers, batch = parse_trial(args.single_trial)
    settings["training"]["batch_size"] = batch
    execution = settings["execution"]
    execution["workers"] = workers
    execution["multiprocessing_context"] = "spawn" if workers else None
    execution["persistent_workers"] = workers > 0
    if args.devices is not None:
        execution["devices"] = args.devices
    if args.accelerator is not None:
        execution["accelerator"] = args.accelerator
    execution["strategy"] = "auto" if execution["devices"] == 1 else "ddp"
    case = _load_case(settings, args.run_dir)
    scale = _normalization_scale(settings, args.run_dir, case)
    pl.seed_everything(settings["run"]["seed"], workers=True)
    module = _joint_module(settings, _model(settings, case), scale)
    profiler = BatchProfiler()
    measurement = Measurement(profiler, args.warmup, args.steps)
    trainer = pl.Trainer(
        accelerator=execution["accelerator"], devices=execution["devices"],
        strategy=_strategy(execution), precision="32-true",
        max_epochs=-1, max_steps=args.warmup + args.steps,
        use_distributed_sampler=False,
        gradient_clip_val=settings["training"]["gradient_clip_val"],
        gradient_clip_algorithm="norm", limit_val_batches=0,
        num_sanity_val_steps=0, enable_checkpointing=False, logger=False,
        enable_progress_bar=False, enable_model_summary=False,
        default_root_dir=str(output), profiler=profiler, callbacks=[measurement],
    )
    trainer.fit(module, datamodule=_data_module(settings, case, pretraining=False))
    report = measurement.report(trainer.global_rank)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / f"rank-{trainer.global_rank}.json", report)
    with atomic_output(output / f"rank-{trainer.global_rank}.csv") as temporary:
        with temporary.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(report["steps"][0]))
            writer.writeheader()
            writer.writerows(report["steps"])
    if trainer.is_global_zero:
        _write_json(output / "settings.json", settings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="saved single-model run containing config.json and data.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="new separate benchmark directory")
    parser.add_argument("--trials", nargs="+", type=parse_trial, default=[(4, 8), (1, 8), (1, 16)])
    parser.add_argument("--warmup", type=int, default=20, help="unmeasured optimizer steps per trial")
    parser.add_argument("--steps", type=int, default=200, help="measured optimizer steps per trial, crossing epochs if needed")
    parser.add_argument("--repeats", type=int, default=1, help="repeat comparisons with rotated trial order")
    parser.add_argument("--devices", type=int, help="override saved device count")
    parser.add_argument("--accelerator", choices=("cpu", "gpu"), help="override saved accelerator")
    parser.add_argument("--single-trial", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.steps < 1 or args.repeats < 1:
        parser.error("warmup must be nonnegative; steps and repeats must be positive")
    if args.devices is not None and args.devices < 1:
        parser.error("devices must be positive")
    args.run_dir = args.run_dir.resolve()
    if args.single_trial is not None:
        _run_trial(args)
        return
    _check_coordinator_environment()
    settings = load_experiment(args.run_dir / "config.json")
    output = benchmark_output(args.output_dir, args.run_dir, settings)
    if output.exists():
        raise FileExistsError(f"use a new benchmark output directory: {output}")
    if len(set(args.trials)) != len(args.trials):
        parser.error("trials must be distinct")
    output.mkdir(parents=True)
    _write_json(output / "benchmark.json", {
        "source_run": str(args.run_dir), "warmup": args.warmup,
        "steps": args.steps, "trials": args.trials, "repeats": args.repeats,
        "scope": "fresh seeded joint training; no validation, checkpointing or plotting",
        "timing": "overlapping host and device-stream intervals; device time includes launch gaps and DDP dependencies",
        "cache": "OS caches are not flushed; repeated trial order rotates",
        "loader": "spawn with persistent workers; saved prefetch and pinning",
        "versions": {"torch": torch.__version__, "lightning": pl.__version__, "cuda": torch.version.cuda},
        "settings": settings,
    })
    summaries = []
    for repeat in range(args.repeats):
        shift = repeat % len(args.trials)
        order = args.trials[shift:] + args.trials[:shift]
        for workers, batch in order:
            trial = output / f"repeat-{repeat}-workers-{workers}-batch-{batch}"
            command = [
                sys.executable, str(Path(__file__).resolve()),
                "--run-dir", str(args.run_dir), "--output-dir", str(trial),
                "--warmup", str(args.warmup), "--steps", str(args.steps),
                "--single-trial", f"{workers}:{batch}",
            ]
            for name in ("devices", "accelerator"):
                if getattr(args, name) is not None:
                    command.extend((f"--{name}", str(getattr(args, name))))
            print(f"Benchmark repeat {repeat + 1}: workers={workers}, batch/GPU={batch}", flush=True)
            devices = args.devices or settings["execution"]["devices"]
            subprocess.run(
                command, check=True,
                env=_worker_environment(single_device=devices == 1),
            )
            reports = [json.loads((trial / f"rank-{rank}.json").read_text()) for rank in range(devices)]
            summary = {
                "repeat": repeat, "workers": workers, "batch_per_rank": batch,
                "global_batch": batch * devices, **summarize_trial(reports),
            }
            _write_json(trial / "summary.json", summary)
            summaries.append(summary)
            _write_json(output / "summary.json", summaries)
            wait = max(rank["timings"]["wait_ms"]["p95"] for rank in summary["ranks"])
            peak = max((rank["peak_allocated_bytes"] or 0) for rank in reports) / 2**30
            print(f"  {summary['windows_per_second']:.2f} windows/s; worst-rank wait p95 {wait:.1f} ms; peak allocated {peak:.2f} GiB", flush=True)
            if any(rank["distinct_trajectories"] < 3 for rank in reports):
                print("  Fewer than three distinct trajectories measured on a rank; increase --steps to sample more source transitions.", flush=True)
    print(f"Benchmark results: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
