"""Reject late-listed invalid LSNO models before starting a comparison campaign."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from operatorbench.experiments import comparisons

from test_comparison_runner import small_comparison


class LSNOComparisonPreflightTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="lsno-comparison-preflight-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = small_comparison(self.root)
        parameters = self.config["models"]
        self.config["models"] = {
            name: parameters[name] for name in ("fno", "sno", "lsno")
        }
        self.path = self.root / "comparison.json"
        self.campaign = (
            Path(self.config["data"]["cases"][0]["artifact_path"])
            / "comparisons"
            / self.config["run"]["name"]
        )

    def assert_comparison_rejected_before_campaign(self, message):
        """Keep real model construction while forbidding every training entry point."""
        self.path.write_text(json.dumps(self.config), encoding="utf-8")
        with (
            patch.object(
                comparisons,
                "_comparison_run",
                side_effect=AssertionError("model run started"),
            ) as run,
            patch.object(
                comparisons,
                "run_experiment",
                side_effect=AssertionError("training started"),
            ) as train,
        ):
            with self.assertRaisesRegex(ValueError, message):
                comparisons.run_comparison(self.path, 0)
        run.assert_not_called()
        train.assert_not_called()
        self.assertFalse(self.campaign.exists())

    def test_last_lsno_invalid_modes_fail_before_earlier_models_run(self):
        """This test aims to verify that comparison preflight rejects invalid LSNO grid modes early.

        Test ID: LCP01
        Given: An 8-by-8 generated case with model order FNO, SNO, LSNO and five LSNO warp modes.
        When: Start the comparison using real constructors for all three models.
        Expect: A modes ValueError before any model run, training call or campaign directory is created.
        Why: Invalid LSNO transport dimensions must not waste earlier FNO/SNO training.
        """
        self.config["models"]["lsno"]["warp_modes"] = 5
        self.assert_comparison_rejected_before_campaign("modes")

    def test_last_lsno_scaled_sigma_fails_before_earlier_models_run(self):
        """This test aims to verify that comparison preflight rejects an oversized effective LSNO sigma.

        Test ID: LCP02
        Given: Model order FNO, SNO, LSNO on grid eight, training grid two and warp_sigma one.
        When: Start the comparison, scaling LSNO's sigma to four and its Gaussian radius to twelve.
        Expect: A sigma ValueError before any model run, training call or campaign directory is created.
        Why: The runtime grid must fit the scaled smoothing radius before a comparison begins training.
        """
        self.config["models"]["lsno"].update(train_grid_size=2, warp_sigma=1.0)
        self.assert_comparison_rejected_before_campaign("sigma")


if __name__ == "__main__":
    unittest.main()
