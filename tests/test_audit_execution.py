"""Check completed-run artifacts before reporting a successful resume."""

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from operatorbench.experiments import execution


class CompletedResumeArtifactTests(unittest.TestCase):
    def test_completed_resume_requires_its_selected_checkpoint(self):
        """This test aims to verify that completed resume rejects a missing checkpoint.

        Test ID: RA01
        Given: A completed run has a saved test result but its selected checkpoint is absent.
        When: Resume with either last or best checkpoint selection after successful data verification.
        Expect: An error identifies the missing checkpoint before the run is reported reusable.
        Why: A completed result must not hide deletion of the model artifact it identifies.
        """
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            directory = root / "artifact" / "runs" / "model"
            directory.mkdir(parents=True)
            (directory / "run.json").write_text(json.dumps({"status": "completed"}))
            (directory / "result.json").write_text(
                json.dumps({"test": {"relative_l2": 0.5}})
            )
            for selection in ("last", "best"):
                with self.subTest(selection=selection), ExitStack() as stack:
                    fixture = Path(__file__).parent / "fixtures" / "single_experiment.json"
                    settings = json.loads(fixture.read_text())
                    settings["data"]["cases"][0]["artifact_path"] = str(root / "artifact")
                    settings["run"].update(name="model", test_checkpoint=selection)
                    config_path = root / "config.json"
                    config_path.write_text(json.dumps(settings))
                    # Isolate coordinator reuse after existing scientific/data checks pass.
                    returns = {
                        "_load_case": object(),
                        "_model": object(),
                    }
                    for name, value in returns.items():
                        stack.enter_context(
                            patch.object(execution, name, return_value=value)
                        )
                    for name in (
                        "_check_devices",
                        "verify_run",
                        "_check_batches",
                        "_normalization_scale",
                    ):
                        stack.enter_context(patch.object(execution, name))
                    stack.enter_context(patch.object(execution.pl, "seed_everything"))
                    with self.assertRaisesRegex(
                        (FileNotFoundError, ValueError), "checkpoint"
                    ):
                        execution.run_experiment(config_path, 0, resume=True)


if __name__ == "__main__":
    unittest.main()
