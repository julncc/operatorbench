"""Check end-to-end model comparisons and saved trajectory identities."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from operatorbench import runner
from operatorbench.experiment_config import load_comparison, load_experiment

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "unified_experiment.json"


def small_comparison(root):
    """Configure three small models and disjoint generated trajectory roles."""
    config = json.loads(EXAMPLE.read_text())
    config["data"]["workers"] = 1
    config["data"]["split"]["n_splits"] = 3
    config["data"]["root"] = str(root / "campaign")
    case = config["data"]["cases"][0]
    del case["path"]
    case["source"]["n_records"] = 6
    case["source"]["parameters"].update({"N": 8, "T": 4, "dt": 0.01})
    config["rollout"] = {"history": 2, "frames": 4}
    config["model"] = {
        "model": "lsno",
        "parameters": {
            "history": 2,
            "channels_per_frame": 1,
            "grid_size": 8,
            "shears": [],
            "core_width": 2,
            "core_layers": 1,
            "warp_flows": 1,
            "warp_width": 2,
            "warp_modes": 2,
            "warp_layers": 1,
            "warp_sigma": 0.5,
            "warp_steps": 1,
        },
    }
    config["pretraining"] = {"enabled": False, "epochs": 1, "learning_rate": 0.001}
    config["training"].update({"epochs": 1, "batch_size": 1, "scheduler_step": 1})
    config["execution"] = {
        "accelerator": "cpu",
        "devices": 1,
        "strategy": "auto",
        "workers": 0,
    }
    config["run"]["name"] = "comparison-test"
    config["comparison"] = {
        "trajectories_per_role": 1,
        "model_parameters": {
            "sno": {"shears": [], "hidden_channels": 4, "n_layers": 1},
            "fno": {"hidden_channels": 4, "n_modes": [4, 4], "n_layers": 1},
        },
    }
    return config


class ComparisonRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.path = cls.root / "experiment.json"
        cls.config = small_comparison(cls.root)
        cls.path.write_text(json.dumps(cls.config))
        cls.output = runner.run_comparison(
            cls.path,
            0,
            source_revisions={"datum": "datum-test", "operatorbench": "operator-test"},
        )
        cls.preparation = cls.root / "campaign" / "diffusion"

    def run_path(self, model):
        return self.preparation / "runs" / f"comparison-test-{model}-fold-0"

    def test_all_cases_create_separate_comparison_images(self):
        """This test aims to verify that an all-case run creates comparisons for both problems.

        Test ID: CR15
        Given: Two small generated cases, one fold and one FNO model.
        When: Generate the data, train the models and compare both cases.
        Expect: Each case has its own saved test comparison image.
        Why: The all-case entry point must connect case selection to real training and plotting.
        """
        config = small_comparison(self.root / "all-cases")
        del config["run"]["case"]
        second = deepcopy(config["data"]["cases"][0])
        second["name"] = "second"
        second["source"]["source_id"] = "second-source"
        config["data"]["cases"].append(second)
        config["comparison"]["models"] = ["fno"]
        del config["comparison"]["model_parameters"]["sno"]
        path = self.root / "all-cases.json"
        path.write_text(json.dumps(config))
        outputs = runner.run_all_comparisons(path)
        self.assertEqual(len(outputs), 2)
        for output in outputs:
            with self.subTest(output=output):
                self.assertTrue((output / "fold-0" / "channel-000.png").is_file())

    def test_each_model_saves_train_and_validation_images(self):
        """This test aims to verify that every trained model saves its requested inspection images.

        Test ID: CR01
        Given: One requested train and validation trajectory for LSNO, SNO and FNO.
        When: Finish the configured one-fold comparison.
        Expect: Each model run has a PNG for both roles and the selected scalar channel.
        Why: Readers need to see each model's predictions on training and validation data.
        """
        for model in ("lsno", "sno", "fno"):
            for role in ("train", "val"):
                with self.subTest(model=model, role=role):
                    path = (
                        self.run_path(model)
                        / "plots"
                        / "predictions"
                        / role
                        / "trajectory-000-channel-000.png"
                    )
                    self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_comparison_uses_each_models_best_validation_checkpoint(self):
        """This test aims to verify that the final image uses each model's best validation checkpoint.

        Test ID: CR02
        Given: Completed LSNO, SNO and FNO runs with best and last checkpoints.
        When: Read the saved fold comparison provenance.
        Expect: Every model's recorded checkpoint is its best-epoch file.
        Why: Test results must not select checkpoints using test data or the final epoch.
        """
        metadata = json.loads((self.output / "fold-0" / "comparison.json").read_text())
        self.assertEqual(list(metadata["checkpoints"]), ["fno", "lsno", "sno"])
        for model, checkpoint in metadata["checkpoints"].items():
            with self.subTest(model=model):
                self.assertEqual(
                    Path(checkpoint).parent, self.run_path(model) / "checkpoints"
                )
                self.assertTrue(Path(checkpoint).name.startswith("best-epoch="))

    def test_comparison_uses_only_saved_test_group(self):
        """This test aims to verify that the comparison uses a test trajectory from the saved fold.

        Test ID: CR03
        Given: Completed model runs using a saved group-based split.
        When: Read the comparison's test identity and the inspection identities.
        Expect: The test record belongs to the fold and its group is absent from both inspection roles.
        Why: Selecting the comparison image must not leak its trajectory into training or validation.
        """
        metadata = json.loads((self.output / "fold-0" / "comparison.json").read_text())
        test_record = metadata["test_record"]
        for model in ("lsno", "sno", "fno"):
            inspection = json.loads(
                (
                    self.run_path(model) / "plots" / "predictions" / "inspection.json"
                ).read_text()
            )
            train = inspection["records"]["train"][0]
            val = inspection["records"]["val"][0]
            self.assertNotEqual(test_record["group_id"], train["group_id"])
            self.assertNotEqual(test_record["group_id"], val["group_id"])
        settings = load_comparison(self.path)["experiment"]
        case = runner._comparison_case(settings, 0, 1)
        self.assertEqual(test_record["record_id"], case.test.record_ids[0])

    def test_models_inspect_the_same_train_and_validation_records(self):
        """This test aims to verify that all models inspect the same records within each role.

        Test ID: CR11
        Given: LSNO, SNO and FNO trained on the same saved fold.
        When: Read their train and validation inspection identities.
        Expect: All three runs identify the same record for each role.
        Why: Visual comparisons should use matching numerical trajectories.
        """
        identities = []
        for model in ("lsno", "sno", "fno"):
            path = self.run_path(model) / "plots" / "predictions" / "inspection.json"
            records = json.loads(path.read_text())["records"]
            identities.append(
                (records["train"][0]["record_id"], records["val"][0]["record_id"])
            )
        self.assertEqual(len(set(identities)), 1)

    def test_each_model_run_records_source_revisions(self):
        """This test aims to verify that each model run records the requested source revisions.

        Test ID: CR13
        Given: A comparison started with Datum and operatorbench revision identifiers.
        When: Read the provenance of each completed model run.
        Expect: Each run records both supplied identifiers.
        Why: All model results must identify the code used to produce them.
        """
        expected = {"datum": "datum-test", "operatorbench": "operator-test"}
        for model in ("lsno", "sno", "fno"):
            with self.subTest(model=model):
                metadata = json.loads((self.run_path(model) / "run.json").read_text())
                self.assertEqual(metadata["source_revisions"], expected)

    def test_resume_rejects_a_missing_completed_result(self):
        """This test aims to verify that resume requires a completed run's test result.

        Test ID: CR14
        Given: A completed FNO run whose result file has been removed.
        When: Resume the model within the comparison.
        Expect: A FileNotFoundError identifies the missing completed run result.
        Why: A comparison must not treat an incomplete saved run as a complete result.
        """
        directory = self.run_path("fno")
        settings = load_experiment(directory / "config.json")
        result = directory / "result.json"
        backup = directory / "result.backup"
        result.rename(backup)
        try:
            with self.assertRaisesRegex(
                FileNotFoundError, "missing completed run result"
            ):
                runner._comparison_run(settings, 0, resume=True, source_revisions=None)
        finally:
            backup.rename(result)

    def test_final_comparison_image_is_saved(self):
        """This test aims to verify that the fold comparison is saved as a PNG.

        Test ID: CR04
        Given: Three models evaluated on the first test trajectory of fold zero.
        When: Finish the comparison.
        Expect: The fold output contains a PNG for channel zero.
        Why: The numerical solution and all model predictions must be inspectable together.
        """
        path = self.output / "fold-0" / "channel-000.png"
        self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_resume_reuses_completed_model_runs(self):
        """This test aims to verify that resuming a comparison does not retrain completed models.

        Test ID: CR05
        Given: A comparison whose three model runs have completed.
        When: Resume it with unchanged settings.
        Expect: No new model training starts.
        Why: An interrupted image stage must not require repeating completed training.
        """
        with patch.object(
            runner, "run_experiment", side_effect=AssertionError("unexpected training")
        ), patch.object(runner, "_inspection_images"), patch.object(
            runner, "_comparison_images"
        ):
            self.assertEqual(
                runner.run_comparison(self.path, 0, resume=True), self.output
            )

    def test_resume_rejects_changed_comparison_plan(self):
        """This test aims to verify that resume rejects changes to the comparison plan.

        Test ID: CR06
        Given: A completed comparison and a changed trajectory image count.
        When: Resume using the altered configuration.
        Expect: A ValueError reports that the plan changed.
        Why: Saved outputs must not be silently mixed with a different request.
        """
        config = small_comparison(self.root)
        config["comparison"]["trajectories_per_role"] = 2
        changed = self.root / "changed.json"
        changed.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "comparison settings.*saved plan"):
            runner.run_comparison(changed, 0, resume=True)

    def test_each_selected_fold_runs_models_in_configured_order(self):
        """This test aims to verify that each selected fold runs the configured model sequence.

        Test ID: CR07
        Given: Five saved folds and the default LSNO, SNO, FNO sequence.
        When: Coordinate the comparison with training and plotting replaced by recorded calls.
        Expect: Each fold starts LSNO, SNO and FNO in order and gets one comparison.
        Why: Array jobs must carry out every selected model and fold once in a predictable order.
        """
        config = small_comparison(self.root)
        config["run"]["name"] = "five-folds"
        config["data"]["root"] = str(self.root / "five-fold-data")
        config["data"]["split"]["n_splits"] = 5
        config["data"]["cases"][0]["source"]["n_records"] = 10
        config["comparison"]["folds"] = [0, 1, 2, 3, 4]
        path = self.root / "five-folds.json"
        path.write_text(json.dumps(config))
        trained, compared = [], []

        def train(settings, case_index, **kwargs):
            trained.append((settings["data"]["fold"], settings["model"]["model"]))
            return self.root / "unused"

        def compare(case, models, output):
            compared.append((case.fold, case.test.group_ids[0], list(models)))

        with patch.object(runner, "_comparison_run", side_effect=train), patch.object(
            runner, "_inspection_images"
        ), patch.object(runner, "_comparison_images", side_effect=compare):
            runner.run_comparison(path, 0)
        expected = [
            (fold, model) for fold in range(5) for model in ("lsno", "sno", "fno")
        ]
        self.assertEqual(trained, expected)
        self.assertEqual([value[0] for value in compared], [0, 1, 2, 3, 4])
        self.assertTrue(all(value[2] == ["lsno", "sno", "fno"] for value in compared))

    def test_selected_folds_use_their_own_test_groups(self):
        """This test aims to verify that distinct cyclic folds select distinct test groups.

        Test ID: CR12
        Given: The saved three-fold group split used by the comparison.
        When: Load folds zero and one.
        Expect: Their selected first test groups are different.
        Why: The comparison for each fold must use that fold's own test membership.
        """
        settings = load_comparison(self.path)["experiment"]
        first = runner._comparison_case(settings, 0, 1)
        second = runner._comparison_case(settings, 1, 1)
        self.assertNotEqual(first.test.group_ids[0], second.test.group_ids[0])

    def test_rejects_image_count_larger_than_a_saved_role(self):
        """This test aims to verify that the requested image count fits the saved role.

        Test ID: CR08
        Given: Two trajectories per role and a request to plot three per role.
        When: Start the comparison.
        Expect: A ValueError identifies the training role before any model runs.
        Why: The runner must not silently plot fewer trajectories than requested.
        """
        config = small_comparison(self.root)
        config["run"]["name"] = "too-many"
        config["comparison"]["trajectories_per_role"] = 3
        path = self.root / "too-many.json"
        path.write_text(json.dumps(config))
        with patch.object(runner, "_comparison_run") as train:
            with self.assertRaisesRegex(ValueError, "train has 2 trajectories"):
                runner.run_comparison(path, 0)
        train.assert_not_called()

    def test_prediction_uses_only_the_initial_history(self):
        """This test aims to verify that plotting forecasts never reads future target frames.

        Test ID: CR09
        Given: Two trajectories with equal initial history and different future frames.
        When: Forecast each trajectory with the same deterministic model.
        Expect: Both predicted trajectories are identical.
        Why: Future numerical data must not enter the model's autoregressive input.
        """

        class CopyLast(torch.nn.Module):
            def forward(self, values):
                return values[:, -1:]

        first = torch.ones((4, 2, 2, 1))
        second = first.clone()
        second[2:] = 100
        prediction = runner._predict_trajectory(
            CopyLast(), torch.device("cpu"), first, 2
        )
        other = runner._predict_trajectory(CopyLast(), torch.device("cpu"), second, 2)
        np.testing.assert_array_equal(prediction, other)

    def test_model_parameters_are_validated_before_training_starts(self):
        """This test aims to verify that incompatible model inputs fail before training.

        Test ID: CR10
        Given: An FNO override with one input channel for a two-frame scalar history.
        When: Start a comparison including FNO.
        Expect: A ValueError identifies the input-channel mismatch before any model runs.
        Why: A late architecture error must not waste completed training of earlier models.
        """
        config = small_comparison(self.root)
        config["run"]["name"] = "invalid-model"
        config["comparison"]["model_parameters"]["fno"]["in_channels"] = 1
        path = self.root / "invalid-model.json"
        path.write_text(json.dumps(config))
        with patch.object(runner, "_comparison_run") as train:
            with self.assertRaisesRegex(ValueError, "input channels"):
                runner.run_comparison(path, 0)
        train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
