"""Regression tests for the generated-case campaign driver."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from operatorbench.datum_toys import _prepare, _report_fold


CONFIG = Path(__file__).resolve().parents[1] / "examples" / "all_experiments.json"


class ToyCampaignTests(unittest.TestCase):
    def test_distributed_smoke_selects_ddp_and_preserves_existing_run_directories(self):
        original, _, single_dir, _ = _prepare(CONFIG, 10, True)
        distributed, _, ddp_dir, _ = _prepare(CONFIG, 10, True, smoke_devices=2)
        self.assertEqual(original["execution"]["devices"], 1)
        self.assertEqual(distributed["execution"]["devices"], 2)
        self.assertEqual(distributed["execution"]["strategy"], "ddp")
        self.assertEqual(distributed["training"], original["training"])
        self.assertEqual(ddp_dir.parent, single_dir.parent)
        self.assertNotEqual(ddp_dir, single_dir)
        for smoke, devices in ((False, 2), (True, 0)):
            with self.assertRaisesRegex(ValueError, "--smoke-devices"):
                _prepare(CONFIG, 10, smoke, smoke_devices=devices)

    def test_interrupted_independent_report_is_hidden_until_retry_succeeds(self):
        campaign, case, _, axis = _prepare(CONFIG, 7, True)
        with TemporaryDirectory() as tmp:
            problem = Path(tmp)
            comparisons = problem / "comparisons"
            comparisons.mkdir()
            (comparisons / "fold-0-metrics.png").write_bytes(b"test plot")
            published = problem / "independent" / "fold-0"
            attempts = []

            def run(module, *args):
                if module == "comparison":
                    return
                self.assertEqual(module, "evaluation")
                report = args[args.index("--output") + 1]
                self.assertFalse(report.is_relative_to(published.parent))
                report.mkdir()
                (report / "metrics.json").write_text("{}")
                attempts.append(report)
                if len(attempts) == 1:
                    raise InterruptedError("evaluation stopped")

            with patch("operatorbench.datum_toys._run", side_effect=run), \
                 patch("operatorbench.datum_toys._check_training", return_value=(1, {})), \
                 patch("operatorbench.datum_toys._check_evaluation") as validate:
                with self.assertRaises(InterruptedError):
                    _report_fold(problem, 0, campaign, case, axis, count=2)
                self.assertFalse(published.exists())
                _report_fold(problem, 0, campaign, case, axis, count=2)
                self.assertTrue((published / "metrics.json").is_file())
                _report_fold(problem, 0, campaign, case, axis, count=2)
                self.assertEqual(len(attempts), 2)
                self.assertEqual([call.args[0] for call in validate.call_args_list],
                                 [attempts[1], published])

    def test_smoke_preserves_training_variants_and_all_groups(self):
        sweep_keys = {8: "diffusivities", 9: "principal_angles_degrees", 10: "wave_speeds",
                      11: "principal_angles_degrees", 12: "speed_multipliers"}
        for index in (0, 2, 3, 4, 7, 8, 9, 10, 11, 12):
            with self.subTest(case=index):
                full, case, production_dir, axis = _prepare(CONFIG, index, False)
                small, reduced, smoke_dir, smoke_axis = _prepare(CONFIG, index, True)
                self.assertEqual(reduced["folds"], case["folds"])
                self.assertEqual(reduced["folds"], list(range(5)))
                self.assertEqual(reduced["split"], case["split"])
                self.assertEqual(axis, sweep_keys.get(index))
                self.assertEqual(smoke_axis, axis)
                variants = 1
                if axis is not None:
                    values = case["source"]["parameters"][axis]
                    self.assertEqual(reduced["source"]["parameters"][axis], values)
                    variants = len(values)
                self.assertEqual(reduced["source"]["n_records"], 5 * variants)
                self.assertEqual(list(small["models"]), list(full["models"]))
                self.assertEqual((small["training"]["epochs"], full["training"]["epochs"]), (1, 1000))
                self.assertEqual(smoke_dir.parent, production_dir.parent)
                self.assertNotEqual(smoke_dir, production_dir)


if __name__ == "__main__":
    unittest.main()
