"""Check comparison path guards before source loading or output publication."""

from operatorbench.experiments import comparisons, inspection, runtime

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from operatorbench.experiments.experiment_config import load_comparison


def campaign(root):
    """Write a complete tiny campaign without preparing or reading its source."""
    config = {
        "data": {
            "workers": 1,
            "cases": [
                {
                    "name": "tiny",
                    "artifact_path": str(root / "artifacts"),
                    "source": {
                        "kind": "generated",
                        "provider": "datum",
                        "source_id": "tiny",
                        "problem": "controlled_diffusion",
                        "n_records": 6,
                        "generation_seed": 31,
                        "parameters": {"N": 8, "T": 3, "ic_max_mode": 2},
                    },
                    "split": {"policy": "group_kfold", "n_splits": 3, "seed": 43},
                    "task": {"fields": ["state"], "history": 1, "frames": 3},
                    "folds": [0],
                }
            ],
        },
        "models": {"fno": {"hidden_channels": 2, "n_modes": [2, 2], "n_layers": 1}},
        "training": {"loss": "mse", "epochs": 1},
        "pretraining": {"enabled": False},
        "execution": {
            "accelerator": "cpu",
            "devices": 1,
            "strategy": "auto",
            "workers": 0,
        },
        "run": {"name": "campaign", "case": "tiny", "seed": 17},
        "visualization": {"trajectories_per_role": 1},
    }
    path = root / "campaign.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


class RunnerSourcePathTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = campaign(self.root)

    def test_missing_resume_campaign_fails_before_loading_or_creating_artifacts(self):
        """This test aims to verify that comparison resume cannot create a missing campaign.

        Test ID: RP01
        Given: A valid generated campaign whose artifact and comparison directories do not exist.
        When: Resume with source loading deliberately raising if reached.
        Expect: FileNotFoundError identifies the missing comparison and no artifact directory appears.
        Why: A resume command must not generate data or create lock files before discovering there is no saved campaign.
        """
        with patch.object(
            comparisons,
            "_comparison_case",
            side_effect=AssertionError("unexpected source load"),
        ) as load:
            with self.assertRaisesRegex(FileNotFoundError, "comparison"):
                comparisons.run_comparison(self.path, 0, resume=True)
        load.assert_not_called()
        self.assertFalse((self.root / "artifacts").exists())
        self.assertEqual({path.name for path in self.root.iterdir()}, {"campaign.json"})

    def test_fresh_campaign_rejects_linked_comparisons_before_source_loading(self):
        """This test aims to verify that a fresh comparison rejects an aliased output parent.

        Test ID: RP02
        Given: artifact/comparisons links to a raw-data directory containing one marker file.
        When: Start the campaign with source loading deliberately raising if reached.
        Expect: A symbolic-link error occurs before loading and the raw directory gains no files.
        Why: Comparison setup must not create plans or locks inside an external collection.
        """
        artifact = self.root / "artifacts"
        artifact.mkdir()
        raw = self.root / "raw"
        raw.mkdir()
        marker = raw / "data.bin"
        marker.write_bytes(b"original raw bytes")
        (artifact / "comparisons").symlink_to(raw, target_is_directory=True)
        with patch.object(
            comparisons,
            "_comparison_case",
            side_effect=AssertionError("unexpected source load"),
        ) as load:
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                comparisons.run_comparison(self.path, 0)
        load.assert_not_called()
        self.assertEqual({path.name for path in raw.iterdir()}, {"data.bin"})
        self.assertEqual(marker.read_bytes(), b"original raw bytes")

    def test_saved_plot_comparisons_reject_output_parent_symlink_before_writes(self):
        """This test aims to verify that saved comparison plotting rejects an aliased output parent.

        Test ID: RP03
        Given: A completed run and a comparisons directory linked to a raw-data directory.
        When: Request saved comparison plots with rendering captured by a mock.
        Expect: A symbolic-link error occurs, rendering is not called and raw data remain unchanged.
        Why: Plot-only commands must honor the same output boundary as training campaigns.
        """
        artifact = self.root / "artifacts"
        directory = artifact / "runs" / "trained"
        directory.mkdir(parents=True)
        (directory / "run.json").write_text('{"status":"completed"}')
        raw = self.root / "raw"
        raw.mkdir()
        (raw / "data.bin").write_bytes(b"unchanged")
        (artifact / "comparisons").symlink_to(raw, target_is_directory=True)
        settings = load_comparison(self.path, case_index=0)["experiment"]
        settings["run"]["name"] = "trained"
        settings["model"] = {"model": "fno"}
        with (
            patch.object(inspection, "load_experiment", return_value=settings),
            patch.object(inspection, "_comparison_images") as render,
        ):
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                inspection.plot_saved_comparisons(artifact)
        render.assert_not_called()
        self.assertEqual({path.name for path in raw.iterdir()}, {"data.bin"})
        self.assertEqual((raw / "data.bin").read_bytes(), b"unchanged")

    def test_named_comparison_symlink_is_rejected(self):
        """This test aims to verify that the comparison path guard rejects a linked named output.

        Test ID: RP04
        Given: A normal comparisons parent whose campaign child links to another directory.
        When: Resolve the campaign output path.
        Expect: A symbolic-link error occurs and the linked target stays empty.
        Why: Checking only the parent would still allow a campaign name to redirect writes.
        """
        artifact = self.root / "artifacts"
        (artifact / "comparisons").mkdir(parents=True)
        target = self.root / "raw"
        target.mkdir()
        (artifact / "comparisons" / "campaign").symlink_to(
            target, target_is_directory=True
        )
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            runtime._comparison_directory(artifact, "campaign")
        self.assertEqual(list(target.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
