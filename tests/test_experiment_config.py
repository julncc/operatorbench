"""Check unified experiment settings without starting a training run."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from operatorbench.data import load_case
from operatorbench.experiment_config import load_experiment
from operatorbench.model_config import load_model
from operatorbench.models import LSNO

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "unified_experiment.json"


class ExperimentConfigTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "experiment.json"
        self.config = json.loads(EXAMPLE.read_text())

    def load(self, config=None):
        self.path.write_text(json.dumps(self.config if config is None else config))
        return load_experiment(self.path)

    def test_example_resolves_data_path(self):
        """This test aims to verify that preparation paths are relative to the JSON file.

        Test ID: EC01
        Given: A case path ../runs/diffusion-data in a configuration directory.
        When: Load the configuration.
        Expect: The case path is the corresponding absolute path.
        Why: Running from another working directory must not select another dataset.
        """
        result = self.load()
        expected = (self.path.parent / "../runs/diffusion-data").resolve()
        self.assertEqual(Path(result["data"]["cases"][0]["path"]), expected)

    def test_loading_does_not_create_preparation(self):
        """This test aims to verify that configuration loading does not generate data.

        Test ID: EC02
        Given: A case pointing to a missing preparation directory.
        When: Load the configuration.
        Expect: The preparation directory remains absent.
        Why: Inspecting settings must not start expensive simulations.
        """
        self.config["data"]["cases"][0]["path"] = "missing"
        self.load()
        self.assertFalse((self.path.parent / "missing").exists())

    def test_training_defaults_are_explicit(self):
        """This test aims to verify that omitted training settings use the full-protocol defaults.

        Test ID: EC03
        Given: Training settings containing only the relative L2 loss.
        When: Load the configuration.
        Expect: Epoch, optimizer, scheduler, batch and clipping settings are present.
        Why: A saved resolved configuration must show the settings used by training.
        """
        self.config["training"] = {"loss": "relative_l2"}
        self.assertEqual(
            self.load()["training"],
            {
                "loss": "relative_l2",
                "epochs": 500,
                "batch_size": 4,
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "scheduler_step": 100,
                "scheduler_gamma": 0.5,
                "gradient_clip_val": 10.0,
                "checkpoint_steps": True,
            },
        )

    def test_lsno_pretraining_defaults_to_tenth_of_joint_epochs(self):
        """This test aims to verify that LSNO pretraining defaults to one tenth of joint epochs.

        Test ID: EC04
        Given: LSNO with 500 joint epochs and an empty pretraining object.
        When: Load the configuration.
        Expect: Pretraining is enabled for 50 epochs at learning rate 0.001.
        Why: The resolved settings must include the default transport stage.
        """
        self.config["pretraining"] = {}
        self.assertEqual(
            self.load()["pretraining"],
            {
                "enabled": True,
                "epochs": 50,
                "learning_rate": 0.001,
            },
        )

    def test_fno_pretraining_is_disabled_by_default(self):
        """This test aims to verify that FNO does not enable transport pretraining.

        Test ID: EC05
        Given: An FNO model and an empty pretraining object.
        When: Load the configuration.
        Expect: Pretraining is disabled.
        Why: The baseline FNO has no transport module to pretrain.
        """
        self.config["model"] = {
            "model": "fno",
            "parameters": {"in_channels": 10, "out_channels": 1},
        }
        self.config["pretraining"] = {}
        self.assertFalse(self.load()["pretraining"]["enabled"])

    def test_pretraining_requires_lsno(self):
        """This test aims to verify that transport pretraining cannot be enabled for SNO.

        Test ID: EC06
        Given: An SNO model with pretraining enabled.
        When: Load the configuration.
        Expect: A ValueError identifies the required LSNO model.
        Why: A model without a warp cannot run transport pretraining.
        """
        self.config["model"]["model"] = "sno"
        with self.assertRaisesRegex(ValueError, "requires an lsno"):
            self.load()

    def test_model_defaults_are_recorded(self):
        """This test aims to verify that the resolved model settings include constructor defaults.

        Test ID: EC07
        Given: An LSNO model with only its required parameters.
        When: Load the configuration.
        Expect: The result includes its core width, warp settings and resolved shear schedule.
        Why: Model defaults affect the architecture and must be recorded.
        """
        self.config["model"]["parameters"].pop("shears")
        params = self.load()["model"]["parameters"]
        self.assertEqual(params["core_width"], 10)
        self.assertEqual(params["warp_modes"], 8)
        self.assertEqual(params["train_grid_size"], 128)
        self.assertEqual(params["shears"], [1, 1, 2, 2, 4, 4])

    def test_model_history_must_match_rollout(self):
        """This test aims to verify that model and rollout history lengths agree.

        Test ID: EC08
        Given: A model history of nine and rollout history of ten.
        When: Load the configuration.
        Expect: A ValueError identifies the history mismatch.
        Why: A different channel history cannot be passed to the model.
        """
        self.config["model"]["parameters"]["history"] = 9
        with self.assertRaisesRegex(ValueError, "history must match"):
            self.load()

    def test_fno_channel_count_must_match_history(self):
        """This test aims to verify that FNO input channels match the selected history.

        Test ID: EC09
        Given: Ten history frames and an FNO with nine input channels and one output channel.
        When: Load the configuration.
        Expect: A ValueError identifies the input-channel mismatch.
        Why: Each frame in the context must supply the expected field channels.
        """
        self.config["model"] = {
            "model": "fno",
            "parameters": {"in_channels": 9, "out_channels": 1},
        }
        self.config["pretraining"] = {}
        with self.assertRaisesRegex(ValueError, "input channels"):
            self.load()

    def test_unknown_model_parameter_is_rejected(self):
        """This test aims to verify that unknown model constructor settings are rejected.

        Test ID: EC10
        Given: An LSNO model containing the misspelled parameter core_wdth.
        When: Load the configuration.
        Expect: A TypeError names model.parameters.
        Why: A typo must not silently leave the architecture unchanged.
        """
        self.config["model"]["parameters"]["core_wdth"] = 5
        with self.assertRaisesRegex(TypeError, "model.parameters"):
            self.load()

    def test_unknown_section_setting_is_rejected(self):
        """This test aims to verify that an unknown training setting is rejected.

        Test ID: EC11
        Given: The misspelled training key epocs.
        When: Load the configuration.
        Expect: A ValueError names the unknown key.
        Why: A typo must not silently change the training duration.
        """
        self.config["training"]["epocs"] = 1
        with self.assertRaisesRegex(ValueError, "epocs"):
            self.load()

    def test_duplicate_json_key_is_rejected(self):
        """This test aims to verify that duplicate JSON keys are rejected.

        Test ID: EC12
        Given: A JSON file containing two data keys.
        When: Load the configuration.
        Expect: A ValueError identifies the duplicate key.
        Why: Repeated settings must not be silently replaced.
        """
        self.path.write_text('{"data": {}, "data": {}}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key.*data"):
            load_experiment(self.path)

    def test_nonfinite_json_number_is_rejected(self):
        """This test aims to verify that nonfinite JSON constants are rejected.

        Test ID: EC13
        Given: A JSON file containing NaN.
        When: Load the configuration.
        Expect: A ValueError identifies the nonfinite number.
        Why: NaN is not a valid reproducible training setting.
        """
        self.path.write_text('{"value": NaN}')
        with self.assertRaisesRegex(ValueError, "nonfinite JSON number"):
            load_experiment(self.path)

    def test_invalid_training_epochs_are_rejected(self):
        """This test aims to verify that training epochs must be positive integers.

        Test ID: EC14
        Given: Epoch counts zero, negative one, true and 1.5.
        When: Load each configuration.
        Expect: Each is rejected with an error naming training.epochs.
        Why: The training duration must be explicit and valid.
        """
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                self.config["training"]["epochs"] = value
                with self.assertRaisesRegex((TypeError, ValueError), "training.epochs"):
                    self.load()

    def test_history_must_leave_a_target(self):
        """This test aims to verify that the selected frames include a target.

        Test ID: EC15
        Given: Ten total frames and a history of ten.
        When: Load the configuration.
        Expect: A ValueError identifies the history and frame relationship.
        Why: A rollout needs at least one frame after the context.
        """
        self.config["rollout"]["frames"] = 10
        with self.assertRaisesRegex(ValueError, "history must be less"):
            self.load()

    def test_unknown_case_is_rejected(self):
        """This test aims to verify that a run must select a declared case.

        Test ID: EC16
        Given: A run selecting a case named wave when only diffusion is declared.
        When: Load the configuration.
        Expect: A ValueError identifies the unknown case.
        Why: The runner must not generate or train on an unintended problem.
        """
        self.config["run"]["case"] = "wave"
        with self.assertRaisesRegex(ValueError, "unknown case.*wave"):
            self.load()

    def test_duplicate_preparation_paths_are_rejected(self):
        """This test aims to verify that distinct cases cannot share a preparation path.

        Test ID: EC17
        Given: Two differently named cases pointing to the same preparation folder.
        When: Load the configuration.
        Expect: A ValueError identifies the duplicate paths.
        Why: A case must not overwrite or silently reuse another case's data.
        """
        other = deepcopy(self.config["data"]["cases"][0])
        other["name"] = "other"
        self.config["data"]["cases"].append(other)
        with self.assertRaisesRegex(ValueError, "case paths must be distinct"):
            self.load()

    def test_run_name_cannot_escape_directory(self):
        """This test aims to verify that the run name is one directory component.

        Test ID: EC18
        Given: Run names containing parent paths or directory separators.
        When: Load each configuration.
        Expect: Each is rejected.
        Why: Artifacts must remain inside the selected preparation's runs directory.
        """
        for name in ("..", "../other", "nested/run", "nested\\run"):
            with self.subTest(name=name):
                self.config["run"]["name"] = name
                with self.assertRaisesRegex(ValueError, "run.name"):
                    self.load()

    def test_invalid_device_count_is_rejected(self):
        """This test aims to verify that the device count must be positive.

        Test ID: EC19
        Given: An execution device count of zero.
        When: Load the configuration.
        Expect: A ValueError identifies execution.devices.
        Why: Training cannot allocate zero workers for computation.
        """
        self.config["execution"]["devices"] = 0
        with self.assertRaisesRegex(ValueError, "execution.devices"):
            self.load()

    def test_requested_checkpoint_is_explicit(self):
        """This test aims to verify that evaluation can select the best saved checkpoint.

        Test ID: EC20
        Given: A run selecting the best checkpoint for testing.
        When: Load the configuration.
        Expect: The resolved test_checkpoint remains best.
        Why: Evaluation must identify which of the saved weights it uses.
        """
        self.config["run"]["test_checkpoint"] = "best"
        self.assertEqual(self.load()["run"]["test_checkpoint"], "best")

    def test_result_can_be_serialized_as_json(self):
        """This test aims to verify that resolved experiment settings are JSON serializable.

        Test ID: EC21
        Given: The example LSNO configuration with defaults.
        When: Serialize its resolved settings and read them back.
        Expect: The settings are unchanged.
        Why: A runner must be able to save the exact configuration it used.
        """
        self.config["model"]["parameters"].pop("shears")
        result = self.load()
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_fold_must_exist(self):
        """This test aims to verify that the selected fold exists in the split.

        Test ID: EC22
        Given: Ten folds numbered zero through nine and a selected fold of ten.
        When: Load the configuration.
        Expect: A ValueError identifies the out-of-range fold.
        Why: A run must use a defined saved membership.
        """
        self.config["data"]["fold"] = 10
        with self.assertRaisesRegex(ValueError, "fold exceeds"):
            self.load()

    def test_generation_and_loading_workers_are_separate(self):
        """This test aims to verify that both worker settings are retained independently.

        Test ID: EC23
        Given: Fifty-two data generation workers and four loading workers.
        When: Load the configuration.
        Expect: Each section retains its own worker count.
        Why: Simulation processes and batch loading processes serve different jobs.
        """
        result = self.load()
        self.assertEqual(result["data"]["workers"], 52)
        self.assertEqual(result["execution"]["workers"], 4)

    def test_example_requests_eight_gpus(self):
        """This test aims to verify that the example requests eight GPUs.

        Test ID: EC35
        Given: The unified example configuration.
        When: Load the configuration.
        Expect: Execution requests the GPU accelerator and eight devices.
        Why: Each example job should use all eight GPUs allocated to it.
        """
        execution = self.load()["execution"]
        self.assertEqual(execution["accelerator"], "gpu")
        self.assertEqual(execution["devices"], 8)

    def test_resolved_model_builds_through_existing_loader(self):
        """This test aims to verify that resolved model settings build an LSNO.

        Test ID: EC24
        Given: A small LSNO with resolved default constructor settings.
        When: Write the model section and load it with the model loader.
        Expect: The resulting LSNO has the configured history and grid.
        Why: The future runner must be able to pass these settings to the model API.
        """
        self.config["model"]["parameters"]["grid_size"] = 8
        self.config["model"]["parameters"]["shears"] = []
        resolved = self.load()
        model_path = self.path.parent / "model.json"
        model_path.write_text(json.dumps(resolved["model"]))
        model = load_model(model_path)
        self.assertIsInstance(model, LSNO)
        self.assertEqual(model.history, 10)
        self.assertEqual(model.grid_size, 8)

    def test_resolved_data_loads_through_existing_loader(self):
        """This test aims to verify that resolved data settings load a saved fold.

        Test ID: EC25
        Given: Six small generated trajectories and three disjoint folds.
        When: Write the resolved data and rollout sections and load diffusion.
        Expect: The training role contains two trajectories with 50 frames.
        Why: The future runner must be able to pass these settings to the data API.
        """
        data = self.config["data"]
        data["workers"] = 1
        data["split"]["n_splits"] = 3
        case = data["cases"][0]
        case["path"] = "generated"
        case["source"]["n_records"] = 6
        case["source"]["parameters"]["N"] = 8
        resolved = self.load()
        data_path = self.path.parent / "data.json"
        data_path.write_text(
            json.dumps({"data": resolved["data"], "rollout": resolved["rollout"]})
        )
        loaded = load_case(data_path, "diffusion")
        self.assertEqual(tuple(loaded.train.trajectories.shape), (2, 50, 8, 8, 1))

    def test_model_defaults_keep_original_initialization(self):
        """This test aims to verify that resolving LSNO defaults preserves its initialized weights.

        Test ID: EC26
        Given: Identical seeds and an LSNO whose shear schedule is omitted.
        When: Construct one model from the original parameters and one from resolved parameters.
        Expect: Their initial state dictionaries match.
        Why: Recording defaults must not change the model being trained.
        """
        params = self.config["model"]["parameters"]
        params["grid_size"] = 8
        params.pop("shears")
        resolved = self.load()["model"]["parameters"]
        torch.manual_seed(17)
        original = LSNO(**params)
        torch.manual_seed(17)
        expanded = LSNO(**resolved)
        for name, value in original.state_dict().items():
            torch.testing.assert_close(value, expanded.state_dict()[name], msg=name)

    def test_overflowed_json_number_is_rejected(self):
        """This test aims to verify that overflowing JSON numbers are rejected.

        Test ID: EC27
        Given: A JSON number written as 1e999.
        When: Load the configuration.
        Expect: A ValueError identifies a nonfinite number.
        Why: A configuration saved for reproduction must contain finite values.
        """
        self.path.write_text('{"value": 1e999}')
        with self.assertRaisesRegex(ValueError, "nonfinite JSON number"):
            load_experiment(self.path)

    def test_invalid_learning_rate_is_rejected(self):
        """This test aims to verify that the joint learning rate must be positive and finite.

        Test ID: EC28
        Given: Learning rates zero, negative one and true.
        When: Load each configuration.
        Expect: Each raises an error naming training.learning_rate.
        Why: Adam must receive a valid explicitly recorded learning rate.
        """
        for value in (0, -1, True):
            with self.subTest(value=value):
                self.config["training"]["learning_rate"] = value
                with self.assertRaisesRegex(
                    (TypeError, ValueError), "training.learning_rate"
                ):
                    self.load()

    def test_invalid_loss_is_rejected(self):
        """This test aims to verify that training accepts only implemented losses.

        Test ID: EC29
        Given: An unimplemented training loss named l1.
        When: Load the configuration.
        Expect: A ValueError identifies training.loss.
        Why: The requested optimization objective must exist.
        """
        self.config["training"]["loss"] = "l1"
        with self.assertRaisesRegex(ValueError, "training.loss"):
            self.load()

    def test_pretraining_duration_can_be_overridden(self):
        """This test aims to verify that an explicit pretraining duration is retained.

        Test ID: EC30
        Given: Seven pretraining epochs and 500 joint epochs.
        When: Load the configuration.
        Expect: Pretraining remains set to seven epochs.
        Why: An explicit choice must not be replaced with the default of 50.
        """
        self.config["pretraining"]["epochs"] = 7
        self.assertEqual(self.load()["pretraining"]["epochs"], 7)

    def test_invalid_pretraining_duration_is_rejected(self):
        """This test aims to verify that pretraining epochs must be positive integers.

        Test ID: EC31
        Given: Pretraining epoch counts zero, true and 1.5.
        When: Load each configuration.
        Expect: Each raises an error naming pretraining.epochs.
        Why: A stage must not silently run for an invalid duration.
        """
        for value in (0, True, 1.5):
            with self.subTest(value=value):
                self.config["pretraining"]["epochs"] = value
                with self.assertRaisesRegex(
                    (TypeError, ValueError), "pretraining.epochs"
                ):
                    self.load()

    def test_negative_loading_workers_are_rejected(self):
        """This test aims to verify that the number of loading workers is nonnegative.

        Test ID: EC32
        Given: A data-loading worker count of negative one.
        When: Load the configuration.
        Expect: A ValueError identifies execution.workers.
        Why: The data loader cannot start a negative number of workers.
        """
        self.config["execution"]["workers"] = -1
        with self.assertRaisesRegex(ValueError, "execution.workers"):
            self.load()

    def test_unknown_checkpoint_choice_is_rejected(self):
        """This test aims to verify that evaluation selects a supported checkpoint.

        Test ID: EC33
        Given: A test checkpoint named intermediate.
        When: Load the configuration.
        Expect: A ValueError names run.test_checkpoint.
        Why: The runner must know exactly which saved model to evaluate.
        """
        self.config["run"]["test_checkpoint"] = "intermediate"
        with self.assertRaisesRegex(ValueError, "run.test_checkpoint"):
            self.load()

    def test_default_test_checkpoint_is_last(self):
        """This test aims to verify that final weights are selected for evaluation by default.

        Test ID: EC34
        Given: A run that does not specify test_checkpoint.
        When: Load the configuration.
        Expect: test_checkpoint is last.
        Why: The full training protocol evaluates its final weights by default.
        """
        del self.config["run"]["test_checkpoint"]
        self.assertEqual(self.load()["run"]["test_checkpoint"], "last")


if __name__ == "____main__":
    unittest.main()
