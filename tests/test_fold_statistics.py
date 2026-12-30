"""Cross-fold metrics for grouped and paired forecasting experiments."""

import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

from operatorbench.inference.fold_statistics import write_fold_statistics


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class FoldStatisticsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.roots = dict.fromkeys(range(5), self.root)
        self.output = self.root / "cross_validation"

    def prepare(self, sweep=False):
        # Six ICs: two in fold 0, one in every other fold. Known fold means
        # make it possible to distinguish an equal-fold mean from the OOF mean.
        parameters = {"diffusivities": [0.01]} if sweep else {"diffusion_trace": 0.02}
        source = {"problem": "controlled_diffusion", "parameters": parameters,
                  "n_records": 6, "generation_seed": 31}
        for fold in range(5):
            self.make_fold(fold, source, sweep)

    def make_fold(self, fold, source, sweep):
        test_indices = [0, 1] if fold == 0 else [fold + 1]
        test = [{"record_id": str(i), "group_id": f"ic-{i}"} for i in test_indices]
        data = {"fold": fold, "source": source, "task": {"history": 2, "frames": 4},
                "split": {"policy": "group_kfold", "n_splits": 5}, "layout": {},
                "membership": {"test": test}}
        checkpoints, hashes, scores = {}, {}, {}
        for offset, model in enumerate(("fno", "sno")):
            run = self.root / "runs" / f"trial-{model}-fold-{fold}"
            config = {"run": {"case": "trial", "fold": fold, "seed": 7, "test_checkpoint": "best"},
                      "model": {"model": model}, "training": {}, "pretraining": {}, "execution": {}}
            save_json(run / "config.json", config)
            save_json(run / "data.json", data)
            save_json(run / "run.json", {"status": "completed"})
            relative = Path("checkpoints") / "best-epoch=000.ckpt"
            checkpoint = run / relative
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(run.name.encode())
            checkpoints[model] = str(checkpoint)
            hashes[model.upper()] = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
            score = 1 + fold + 10 * offset
            save_json(run / "result.json", {"checkpoint": str(relative), "test": {"test/relative_l2_full": score}})
            scores[model.upper()] = score
        save_json(self.root / "comparisons" / "trial" / f"fold-{fold}" / "comparison.json",
                  {"fold": fold, "checkpoints": checkpoints})
        base = self.root / "independent" / f"fold-{fold}"
        points = [(0.005, "extrapolation"), (0.01, "seen"), (0.02, "extrapolation")] if sweep else [(0.01, "fixed")]
        rows = []
        for kappa, kind in points:
            report = base / f"kappa-{kappa}" if sweep else base
            independent = {**source, "generation_seed": 32, "n_records": 2,
                           "parameters": {"diffusion_trace": 2 * kappa}}
            records = [{"group_id": f"new-{i}", "record_id": f"new-{i}-{kappa}"} for i in range(2)]
            save_json(report / "evaluation.json",
                      {"fold": fold, "training_source": source, "source": independent,
                       "models": hashes, "history": 2, "forecast_steps": 2,
                       "records": records, "observation_times": [0, 1, 2, 3]})
            metrics = {label: {"full_relative_l2_mean": score + kappa} for label, score in scores.items()}
            save_json(report / "metrics.json", metrics)
            rows.extend((kappa, kind, label, stats["full_relative_l2_mean"]) for label, stats in metrics.items())
        if sweep:
            with (base / "by_diffusivity.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("diffusivity", "test_type", "model", "mean_full_relative_l2"))
                writer.writerows(rows)

    def summarize(self):
        write_fold_statistics(self.roots, self.output, run_name="trial")

    def test_uneven_folds_have_distinct_equal_fold_and_pooled_means(self):
        self.prepare()
        self.summarize()
        main = read_csv(self.output / "held_out_folds.csv")
        independent = read_csv(self.output / "independent_folds.csv")
        self.assertEqual([r["model"] for r in main], ["FNO", "SNO"])
        for offset, row in enumerate(main):
            scores = [1 + i + 10 * offset for i in range(5)]
            self.assertEqual([float(row[f"fold_{i}"]) for i in range(5)], scores)
            self.assertEqual(float(row["mean_full_relative_l2"]), 3 + 10 * offset)
            self.assertAlmostEqual(float(row["sd_across_folds"]), math.sqrt(2.5))
            self.assertAlmostEqual(float(row["oof_mean_full_relative_l2"]), 16 / 6 + 10 * offset)
            self.assertEqual(int(row["n_test_trajectories"]), 6)
            self.assertEqual(independent[offset]["n_ics"], "2")
            self.assertEqual(independent[offset]["test_type"], "fixed")

    def test_sweep_preserves_one_row_per_model_and_parameter(self):
        self.prepare(sweep=True)
        self.summarize()
        rows = read_csv(self.output / "independent_folds.csv")
        self.assertEqual(len(rows), 6)
        for row in rows:
            kappa = float(row["value"])
            expected = 3 if row["model"] == "FNO" else 13
            self.assertAlmostEqual(float(row["mean_full_relative_l2"]), expected + kappa)
            self.assertAlmostEqual(float(row["sd_across_folds"]), math.sqrt(2.5))
            self.assertEqual(row["parameter"], "diffusivity")
            self.assertEqual(row["test_type"], "seen" if kappa == 0.01 else "extrapolation")

    def test_incomplete_folds_do_not_publish_a_summary(self):
        self.roots.pop(4)
        with self.assertRaisesRegex(ValueError, "completed folds"):
            self.summarize()
        self.assertFalse(self.output.exists())

    def test_repeated_test_group_is_rejected_even_with_distinct_record_ids(self):
        self.prepare()
        for data_path in self.root.glob("runs/*-fold-4/data.json"):
            data = json.loads(data_path.read_text())
            data["membership"]["test"][0]["group_id"] = "ic-0"
            save_json(data_path, data)
        with self.assertRaisesRegex(ValueError, "overlapping held-out"):
            self.summarize()
        self.assertFalse(self.output.exists())

    def test_unmatched_independent_ics_or_wrong_checkpoint_is_rejected(self):
        self.prepare()
        path = self.root / "independent" / "fold-4" / "evaluation.json"
        original = path.read_text()
        for field in ("records", "models"):
            with self.subTest(field=field):
                meta = json.loads(original)
                if field == "records":
                    meta[field][0]["group_id"] = "different-ic"
                else:
                    meta[field]["FNO"]["checkpoint_sha256"] = "different-checkpoint"
                save_json(path, meta)
                with self.assertRaises(ValueError):
                    self.summarize()
                self.assertFalse(self.output.exists())
