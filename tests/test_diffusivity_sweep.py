import csv
import json
from pathlib import Path
import tempfile
import unittest

from operatorbench.inference.diffusivity_sweep import sweep_points, write_sweep_summary
from operatorbench.inference.parameter_sweep import SWEEP_PARAMETERS


class DiffusivitySweepTests(unittest.TestCase):
    def test_speed_and_periodic_angle_points(self):
        for parameter in ("wave_speed", "speed_multiplier"):
            points = sweep_points([1, 0.5, 1.5], parameter)
            self.assertEqual(list(points), [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75])
            self.assertEqual(points[0.25], "extrapolation")
            self.assertEqual(points[1.25], "interpolation")
        angles = sweep_points([-30, 0, 30, 60, 90, 120], "principal_angle_degrees")
        self.assertEqual(list(angles), list(range(0, 180, 15)))
        self.assertEqual(angles[165], "interpolation")
        self.assertNotIn("extrapolation", angles.values())

    def test_only_five_campaign_cases_declare_a_sweep(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "all_experiments.json"
        cases = json.loads(path.read_text())["data"]["cases"]
        axes = {i: key for i, case in enumerate(cases)
                for key in SWEEP_PARAMETERS if key in case["source"]["parameters"]}
        self.assertEqual(axes, {8: "diffusivities", 9: "principal_angles_degrees",
                                10: "wave_speeds", 11: "principal_angles_degrees",
                                12: "speed_multipliers"})
        for i, key in axes.items():
            source = cases[i]["source"]
            self.assertEqual(source["n_records"] % len(source["parameters"][key]), 0)

    def test_sweep_uses_log_midpoints_and_two_extrapolation_tests(self):
        points = sweep_points([0.04, 0.01, 0.0025])
        self.assertEqual(list(points), [0.00125, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08])
        self.assertEqual(points[0.005], "interpolation")
        self.assertEqual(points[0.08], "extrapolation")
        self.assertEqual(points[0.04], "seen")

    def test_summary_matches_initial_fields_and_checkpoints_across_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            points = {0.01: "seen", 0.02: "interpolation"}
            reports = {}
            for i, kappa in enumerate(points):
                report = root / str(kappa)
                report.mkdir()
                reports[kappa] = report
                groups = ["ic1", "ic2"] if i == 0 else ["ic2", "ic1"]
                meta = {"source": {"parameters": {"diffusion_trace": 2 * kappa}},
                        "training_source": {"problem": "controlled_diffusion",
                                            "parameters": {"diffusivities": [0.01]}},
                        "models": {"SNO": {"checkpoint_sha256": "sno-model"},
                                   "FNO": {"checkpoint_sha256": "fno-model"}},
                        "records": [{"group_id": group} for group in groups]}
                (report / "evaluation.json").write_text(json.dumps(meta))
                with (report / "per_trajectory.csv").open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(("group_id", "model", "full_relative_l2"))
                    for group in reversed(groups):
                        for model in ("SNO", "FNO"):
                            writer.writerow((group, model, (1 if group == "ic1" else 3) * kappa))
            write_sweep_summary(root, points, reports)
            self.assertGreater((root / "relative_l2_by_diffusivity.png").stat().st_size, 100)
            with (root / "by_diffusivity.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 4)
            for row in rows:
                kappa = float(row["diffusivity"])
                self.assertAlmostEqual(float(row["mean_full_relative_l2"]), 2 * kappa)
                self.assertAlmostEqual(float(row["ci95_lower"]), kappa)
                self.assertAlmostEqual(float(row["ci95_upper"]), 3 * kappa)
            meta["records"][0]["group_id"] = "another-ic"
            (report / "evaluation.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "unpaired initial conditions"):
                write_sweep_summary(root, points, reports)
            meta["records"][0]["group_id"] = groups[0]
            meta["models"]["FNO"]["checkpoint_sha256"] = "different"
            (report / "evaluation.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "checkpoint selection"):
                write_sweep_summary(root, points, reports)
