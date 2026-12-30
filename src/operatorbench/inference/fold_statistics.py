"""Summarize full-rollout relative L2 across five completed group folds."""

import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

from operatorbench.inference.parameter_sweep import SWEEP_PARAMETERS, sweep_points
from operatorbench.utils import atomic_output, file_sha256, read_json


FOLDS = range(5)
FOLD_COLUMNS = tuple(f"fold_{i}" for i in FOLDS)


def _score(value):
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError("fold relative L2 must be finite and nonnegative")
    return value


def _main_result(root, run_name, fold):
    comparison = read_json(root / "comparisons" / run_name / f"fold-{fold}" / "comparison.json")
    if comparison["fold"] != fold or not comparison["checkpoints"]:
        raise ValueError(f"missing or incorrect fold in main comparison: {fold}")
    scores, settings, hashes = {}, {}, {}
    snapshot = None
    for model, saved in comparison["checkpoints"].items():
        checkpoint = Path(saved)
        # Rebase paths recorded inside the training container onto the supplied root.
        run = root / "runs" / checkpoint.parents[1].name
        config = read_json(run / "config.json")
        result = read_json(run / "result.json")
        data = read_json(run / "data.json")
        if (read_json(run / "run.json")["status"] != "completed"
                or config["run"]["fold"] != fold or data["fold"] != fold
                or config["model"]["model"] != model
                or Path(result["checkpoint"]).parts != checkpoint.parts[-2:]):
            raise ValueError(f"incomplete or mismatched training run: {run}")
        if snapshot is not None and snapshot != data:
            raise ValueError(f"models used different data in fold {fold}")
        snapshot = data
        label = model.upper()
        settings[label] = (config["run"]["case"], config["run"]["seed"],
                           config["run"]["test_checkpoint"], config["model"],
                           config["training"], config["pretraining"], config["execution"])
        scores[label] = _score(result["test"]["test/relative_l2_full"])
        hashes[label] = file_sha256(run / result["checkpoint"])
    return snapshot, settings, scores, hashes


def _independent_result(root, fold, snapshot, hashes):
    source = snapshot["source"]
    keys = source["parameters"].keys() & SWEEP_PARAMETERS.keys()
    axis, points = "", {"": "fixed"}
    reported = {}
    if keys:
        key, = keys
        axis, _ = SWEEP_PARAMETERS[key]
        points = sweep_points(source["parameters"][key], axis)
        with (root / f"by_{axis}.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                identity = (float(row[axis]), row["test_type"], row["model"])
                if identity in reported:
                    raise ValueError(f"duplicate sweep score in {root}")
                reported[identity] = _score(row["mean_full_relative_l2"])
    scores, population = {}, {}
    for value, kind in points.items():
        prefix = "kappa" if axis == "diffusivity" else axis
        path = root / f"{prefix}-{value}" if axis else root
        meta = read_json(path / "evaluation.json")
        metrics = read_json(path / "metrics.json")
        if (meta["fold"] != fold or meta["training_source"] != source
                or {m: v["checkpoint_sha256"] for m, v in meta["models"].items()} != hashes
                or metrics.keys() != hashes.keys()):
            raise ValueError(f"independent evaluation differs from the trained models: {path}")
        if (meta["history"] != snapshot["task"]["history"]
                or meta["forecast_steps"] != snapshot["task"]["frames"] - meta["history"]):
            raise ValueError(f"independent evaluation has a different forecast task: {path}")
        identities = sorted((r["group_id"], r["record_id"]) for r in meta["records"])
        if not identities or len({r[0] for r in identities}) != len(identities):
            raise ValueError(f"expected one record per independent initial condition: {path}")
        population[value] = (meta["source"], identities, meta["observation_times"])
        for model, stats in metrics.items():
            identity = (value, kind, model)
            scores[identity] = _score(stats["full_relative_l2_mean"])
            if axis and (identity not in reported or not isclose(reported[identity], scores[identity])):
                raise ValueError(f"sweep summary disagrees with {path} for {model}")
    if axis and scores.keys() != reported.keys():
        raise ValueError(f"sweep settings or models differ from the configured sweep: {root}")
    return axis, population, scores


def _stats(values):
    return (*values, mean(values), stdev(values))


def _write(path, columns, rows):
    with atomic_output(path) as temp, temp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def write_fold_statistics(fold_roots, output, *, run_name, independent_roots=None):
    """Write per-fold means and their descriptive sample SD (ddof=1).

    Each mapping is keyed by fold 0 through 4. By default, read independent
    reports from the batch job's independent/fold-i folders. Main-fold errors
    also yield a trajectory-weighted out-of-fold mean. Independent errors across
    folds use the same initial conditions and measure variation between fits.
    """
    if set(fold_roots) != set(FOLDS):
        raise ValueError("five-fold statistics require completed folds 0 through 4")
    if independent_roots is None:
        independent_roots = {
            i: Path(path) / "independent" / f"fold-{i}" for i, path in fold_roots.items()
        }
    if set(independent_roots) != set(FOLDS):
        raise ValueError("independent reports are required for all five folds")

    held_out, independent, counts = [], [], []
    tested_ids, tested_groups = set(), set()
    for fold in FOLDS:
        data, settings, main_scores, hashes = _main_result(Path(fold_roots[fold]), run_name, fold)
        axis, population, indep_scores = _independent_result(
            Path(independent_roots[fold]), fold, data, hashes
        )
        controls = (settings, data["source"], data["task"], data["split"], data["layout"], population)
        if fold == 0:
            reference = controls
            if data["split"].get("policy") != "group_kfold" or data["split"].get("n_splits") != 5:
                raise ValueError("main scores must come from a five-fold group split")
        elif controls != reference:
            raise ValueError(f"model settings, source or independent population differ in fold {fold}")
        test = data["membership"]["test"]
        ids = {r["record_id"] for r in test}
        groups = {r["group_id"] for r in test}
        if (not ids or len(ids) != len(test) or ids & tested_ids or groups & tested_groups):
            raise ValueError(f"empty or overlapping held-out membership in fold {fold}")
        tested_ids.update(ids)
        tested_groups.update(groups)
        counts.append(len(test))
        held_out.append(main_scores)
        independent.append(indep_scores)

    if len(tested_ids) != data["source"]["n_records"]:
        raise ValueError("held-out folds do not cover the full generated population")
    main_rows, independent_rows = [], []
    for model in sorted(held_out[0]):
        values = [score[model] for score in held_out]
        weighted = sum(n * v for n, v in zip(counts, values)) / sum(counts)
        main_rows.append((model, *_stats(values), sum(counts), weighted))
    for key in sorted(independent[0]):
        value, kind, model = key
        values = [score[key] for score in independent]
        independent_rows.append((model, axis, value, kind, len(population[value][1]), *_stats(values)))

    output = Path(output)
    stats_columns = (*FOLD_COLUMNS, "mean_full_relative_l2", "sd_across_folds")
    _write(output / "held_out_folds.csv",
           ("model", *stats_columns, "n_test_trajectories", "oof_mean_full_relative_l2"), main_rows)
    _write(output / "independent_folds.csv",
           ("model", "parameter", "value", "test_type", "n_ics", *stats_columns), independent_rows)
