"""Check training-only scaling through saved experiments and predictions."""

from operatorbench.experiments import execution, run_data, run_models

from dataclasses import replace
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from operatorbench.inference.prediction import predict_trajectory
from operatorbench.experiments.experiment_config import load_experiment
from operatorbench.experiments.experiment_files import verify_run
from operatorbench.models import LSNO
from operatorbench.training.transport_pretraining import TransportPretraining


class AddOne(nn.Module):
    def forward(self, inputs):
        return inputs[:, -2:] + 1


class NormalizationWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        fixture = Path(__file__).parent / "fixtures" / "single_experiment.json"
        config = json.loads(fixture.read_text())
        config["data"]["workers"] = 1
        config["data"]["cases"][0]["split"]["n_splits"] = 3
        source = config["data"]["cases"][0]
        source["artifact_path"] = str(cls.root / "diffusion")
        source["source"]["n_records"] = 6
        source["source"]["parameters"].update({"N": 8, "T": 4, "dt": 0.01})
        source["task"].update({"history": 2, "frames": 4})
        config["model"]["parameters"] = {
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
        }
        config["training"] = {
            "loss": "mse",
            "normalization": "max_abs",
            "epochs": 1,
            "batch_size": 1,
            "scheduler_step": 1,
        }
        config["pretraining"] = {"enabled": True, "epochs": 1, "learning_rate": 0.001}
        config["execution"] = {
            "accelerator": "cpu",
            "devices": 1,
            "strategy": "auto",
            "workers": 0,
        }
        config["run"]["name"] = "normalized"
        cls.config = cls.root / "config.json"
        cls.config.write_text(json.dumps(config))
        cls.run_dir = execution.run_experiment(cls.config, 0, inspection_count=1)
        cls.settings = load_experiment(cls.run_dir / "config.json")
        cls.case = execution._load_case(cls.settings)
        cls.statistics = json.loads((cls.run_dir / "normalization.json").read_text())

    def test_saved_scale_is_fitted_on_training_trajectories(self):
        """This test aims to verify that the saved scale uses the training fold.

        Test ID: NW01
        Given: A completed normalized experiment and its saved training trajectories.
        When: Read its normalization statistics.
        Expect: Each saved scale is the maximum absolute training value for its channel.
        Why: Normalization must use the actual training data without refitting held-out roles.
        """
        expected = self.case.train.trajectories.abs().amax(dim=(0, 1, 2, 3))
        torch.testing.assert_close(torch.tensor(self.statistics["scale"]), expected)

    def test_saved_statistics_identify_training_records(self):
        """This test aims to verify that normalization records its training membership.

        Test ID: NW02
        Given: A completed normalized experiment.
        When: Read normalization.json.
        Expect: The recorded fold and record IDs match its saved training role.
        Why: The source of the fitted statistics must be auditable.
        """
        self.assertEqual(self.statistics["fold"], self.case.fold)
        self.assertEqual(
            [item["record_id"] for item in self.statistics["training"]],
            list(self.case.train.record_ids),
        )

    def test_held_out_values_do_not_change_fitted_scale(self):
        """This test aims to verify that held-out values cannot affect the fitted scale.

        Test ID: NW03
        Given: The same training role and validation fields increased by one thousand.
        When: Fit statistics for both cases.
        Expect: The fitted scales are equal.
        Why: Validation must not influence preprocessing statistics.
        """
        altered = replace(
            self.case,
            val=replace(self.case.val, trajectories=self.case.val.trajectories + 1000),
        )
        self.assertEqual(
            run_data._fit_normalization(self.settings, self.case)["scale"],
            run_data._fit_normalization(self.settings, altered)["scale"],
        )

    def test_pretraining_checkpoint_contains_saved_scale(self):
        """This test aims to verify that transport pretraining saves its input scale.

        Test ID: NW04
        Given: A completed transport pretraining stage with normalized inputs.
        When: Read its last checkpoint.
        Expect: Its scale matches normalization.json.
        Why: Joint training must restore transport weights fitted in the same units.
        """
        checkpoint = torch.load(
            self.run_dir / "pretraining" / "checkpoints" / "last.ckpt",
            map_location="cpu",
            weights_only=True,
        )
        torch.testing.assert_close(
            checkpoint["state_dict"]["normalization_scale"],
            torch.tensor(self.statistics["scale"]),
        )

    def test_test_values_do_not_change_fitted_scale(self):
        """This test aims to verify that test values cannot affect the fitted scale.

        Test ID: NW12
        Given: The same training role and test fields increased by one thousand.
        When: Fit statistics for both cases.
        Expect: The fitted scales are equal.
        Why: Test data must not influence preprocessing statistics.
        """
        altered = replace(
            self.case,
            test=replace(
                self.case.test, trajectories=self.case.test.trajectories + 1000
            ),
        )
        self.assertEqual(
            run_data._fit_normalization(self.settings, self.case)["scale"],
            run_data._fit_normalization(self.settings, altered)["scale"],
        )

    def test_joint_checkpoint_contains_saved_scale(self):
        """This test aims to verify that joint training saves its input scale.

        Test ID: NW05
        Given: A completed normalized joint-training stage.
        When: Read the validation-selected checkpoint.
        Expect: Its scale matches normalization.json.
        Why: Resume and later evaluation must recover the training units.
        """
        checkpoint = torch.load(
            run_models._checkpoint(self.settings, self.run_dir),
            map_location="cpu",
            weights_only=True,
        )
        torch.testing.assert_close(
            checkpoint["state_dict"]["normalization_scale"],
            torch.tensor(self.statistics["scale"]),
        )

    def test_changed_statistics_are_rejected(self):
        """This test aims to verify that a run rejects modified normalization statistics.

        Test ID: NW06
        Given: A copy of a completed run whose saved scale has been changed.
        When: Verify the run.
        Expect: A ValueError reports the changed normalization file.
        Why: Resume and plotting must not silently use different units.
        """
        with tempfile.TemporaryDirectory() as temporary:
            copy = Path(temporary) / "run"
            shutil.copytree(self.run_dir, copy)
            path = copy / "normalization.json"
            statistics = json.loads(path.read_text())
            statistics["scale"][0] *= 2
            path.write_text(json.dumps(statistics))
            with self.assertRaisesRegex(ValueError, "normalization.json has changed"):
                verify_run(copy, self.settings)

    def test_checkpoint_with_different_scale_is_rejected(self):
        """This test aims to verify that checkpoints cannot use another normalization scale.

        Test ID: NW07
        Given: A checkpoint with scale two and a run with scale four.
        When: Verify the checkpoint against the run's scale.
        Expect: A ValueError reports the mismatch.
        Why: Model weights and their input units must stay together.
        """
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.ckpt"
            torch.save(
                {"state_dict": {"normalization_scale": torch.tensor([2.0])}}, path
            )
            with self.assertRaisesRegex(ValueError, "checkpoint normalization"):
                run_models._check_checkpoint_normalization(path, torch.tensor([4.0]))

    def test_scale_for_different_training_membership_is_rejected(self):
        """This test aims to verify that saved scales belong to the selected training records.

        Test ID: NW10
        Given: A saved scale and a case whose first training record ID differs.
        When: Load the saved normalization for that case.
        Expect: A ValueError reports that the training fold does not match.
        Why: Statistics must not be reused for a different training population.
        """
        snapshot = deepcopy(self.case.snapshot)
        snapshot["membership"]["train"][0]["record_id"] = "other"
        altered = replace(self.case, snapshot=snapshot)
        with self.assertRaisesRegex(ValueError, "selected training data"):
            run_data._normalization_scale(self.settings, self.run_dir, altered)

    def test_unknown_normalization_method_is_rejected(self):
        """This test aims to verify that the experiment rejects unknown normalization methods.

        Test ID: NW11
        Given: An experiment configured with a normalization method named mystery.
        When: Read the experiment settings.
        Expect: A ValueError names the allowed normalization methods.
        Why: An unrecognized setting must never silently disable normalization.
        """
        settings = json.loads(self.config.read_text())
        settings["training"]["normalization"] = "mystery"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            path.write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, "training.normalization"):
                load_experiment(path)

    def test_forecast_is_returned_in_physical_units(self):
        """This test aims to verify that saved-run forecasts are restored to physical units.

        Test ID: NW08
        Given: A model adding one normalized unit to each channel, scales two and four,
            and a physical initial frame (two, four).
        When: Predict one frame using the saved scales.
        Expect: The physical prediction is (four, eight).
        Why: Inspection and comparison figures must use the original field units.
        """
        trajectory = torch.tensor([[[[2.0, 4.0]]], [[[0.0, 0.0]]]])
        result = predict_trajectory(
            AddOne(),
            torch.device("cpu"),
            trajectory,
            1,
            normalization_scale=torch.tensor([2.0, 4.0]),
        )
        torch.testing.assert_close(
            torch.from_numpy(result).flatten(), torch.tensor([4.0, 8.0])
        )

    def test_pretraining_loss_uses_normalized_fields(self):
        """This test aims to verify that transport pretraining uses normalized inputs and targets.

        Test ID: NW09
        Given: An identity-initialized LSNO, history two, target four and scale two.
        When: Compute one pretraining MSE.
        Expect: The loss is one in normalized units.
        Why: Transport pretraining and joint training must use the same field scale.
        """
        model = LSNO(
            1,
            1,
            8,
            shears=[],
            core_width=2,
            core_layers=1,
            warp_flows=1,
            warp_width=2,
            warp_modes=2,
            warp_layers=1,
            warp_sigma=0.5,
            warp_steps=1,
        )
        module = TransportPretraining(
            model, loss="mse", normalization_scale=torch.tensor([2.0])
        )
        context = torch.full((1, 1, 8, 8, 1), 2.0)
        target = torch.full((1, 1, 8, 8, 1), 4.0)
        with patch.object(module, "log"):
            loss = module.training_step((context, target), 0)
        torch.testing.assert_close(loss, torch.tensor(1.0), atol=1e-5, rtol=1e-5)
