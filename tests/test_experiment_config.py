"""Check unified experiment settings without starting a training run."""

from copy import deepcopy
import json
import multiprocessing
from pathlib import Path
import tempfile
import unittest

import torch

from operatorbench.experiments.experiment_config import (
    load_comparison,
    load_experiment,
    selected_case,
)
from operatorbench.data.case_data import load_source_case
from operatorbench.models.model_config import load_model
from operatorbench.models import LSNO

EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "single_experiment.json"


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
        self.assertEqual(Path(result["data"]["cases"][0]["artifact_path"]), expected)

    def test_loading_does_not_create_preparation(self):
        """This test aims to verify that configuration loading does not generate data.

        Test ID: EC02
        Given: A case pointing to a missing preparation directory.
        When: Load the configuration.
        Expect: The preparation directory remains absent.
        Why: Inspecting settings must not start expensive simulations.
        """
        self.config["data"]["cases"][0]["artifact_path"] = "missing"
        self.load()
        self.assertFalse((self.path.parent / "missing").exists())

    def test_training_defaults_are_explicit(self):
        """This test aims to verify that omitted training settings use the full-protocol defaults.

        Test ID: EC03
        Given: Training settings containing only the relative L2 loss.
        When: Load the configuration.
        Expect: Epoch, optimizer, scheduler, batch, clipping and window defaults are present.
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
                "rollout_steps": None,
                "window_stride": 1,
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
        self.config["data"]["cases"][0]["task"]["frames"] = 10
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
        with self.assertRaisesRegex(ValueError, "case artifact paths must be distinct"):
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
        self.config["run"]["fold"] = 10
        with self.assertRaisesRegex(ValueError, "run.fold.*not selected"):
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
        self.config["model"]["parameters"]["grid_size"] = 16
        self.config["model"]["parameters"]["shears"] = []
        resolved = self.load()
        model_path = self.path.parent / "model.json"
        model_path.write_text(json.dumps(resolved["model"]))
        model = load_model(model_path)
        self.assertIsInstance(model, LSNO)
        self.assertEqual(model.history, 10)
        self.assertEqual(model.grid_size, 16)

    def test_resolved_data_loads_generated_preparation(self):
        """This test aims to verify that a resolved generated case loads its saved fold.

        Test ID: EC25
        Given: Six small generated trajectories, three folds and fifty selected frames.
        When: Resolve the experiment and load its selected CaseConfig.
        Expect: The training role contains two trajectories with fifty 8-by-8 frames.
        Why: The runner must pass the resolved declaration through the source loader.
        """
        case = self.config["data"]["cases"][0]
        case["split"]["n_splits"] = 3
        case["artifact_path"] = "generated"
        case["source"]["n_records"] = 6
        case["source"]["parameters"]["N"] = 8
        settings = self.load()
        loaded = load_source_case(
            selected_case(settings), settings["run"]["fold"], workers=1
        )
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
        params["grid_size"] = 16  # The default warp uses eight modes on each axis.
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

    def well_case(self):
        """Use an unread local Well declaration with two selected fields."""
        return {
            "name": "well",
            "artifact_path": "runs/well",
            "source": {
                "kind": "external",
                "provider": "the_well",
                "source_id": "well",
                "dataset_id": "release-a",
                "dataset_name": "helmholtz_staircase",
                "data_path": "raw/well",
            },
            "split": {"policy": "official"},
            "task": {"fields": ["pressure", "velocity"], "history": 10, "frames": 50},
            "folds": [0],
        }

    def test_well_paths_resolve_without_reading_data(self):
        """This test aims to verify that external source paths resolve without HDF5 access.

        Test ID: EC36
        Given: A Well case whose raw and artifact directories do not exist.
        When: Load it with pretraining disabled.
        Expect: Both paths are absolute and both directories remain absent.
        Why: Configuration inspection must not read, download or create source data.
        """
        self.config["data"]["cases"] = [self.well_case()]
        self.config["run"]["case"] = "well"
        self.config["pretraining"]["enabled"] = False
        case = selected_case(self.load())
        self.assertEqual(case.source.data_path, self.path.parent / "raw/well")
        self.assertEqual(case.artifact_path, self.path.parent / "runs/well")
        self.assertFalse(case.source.data_path.exists())
        self.assertFalse(case.artifact_path.exists())

    def test_well_pretraining_is_accepted_without_reading_sources(self):
        """This test aims to verify that LSNO transport pretraining accepts Well declarations.

        Test ID: EC37
        Given: A generated case and a Well case with global pretraining enabled.
        When: Load the experiment while selecting either source kind.
        Expect: Pretraining remains enabled and the absent native directory stays absent.
        Why: The source format must not prohibit the same model's transport stage.
        """
        self.config["data"]["cases"].append(self.well_case())
        for name in (self.config["data"]["cases"][0]["name"], "well"):
            with self.subTest(case=name):
                self.config["run"].update(case=name, fold=0)
                settings = self.load()
                self.assertTrue(settings["pretraining"]["enabled"])
                self.assertFalse((self.path.parent / "raw/well").exists())

    def test_default_selection_uses_first_case_and_its_first_fold(self):
        """This test aims to verify that omitted run selection follows explicit case ordering.

        Test ID: EC38
        Given: A first case with folds seven and two and no run case or fold.
        When: Load the experiment.
        Expect: The run selects diffusion and fold seven.
        Why: Saved worker settings must record the exact default membership.
        """
        del self.config["run"]["case"]
        self.config["data"]["cases"][0]["folds"] = [7, 2]
        run = self.load()["run"]
        self.assertEqual((run["case"], run["fold"]), ("diffusion", 7))

    def test_case_index_selection_precedes_history_validation(self):
        """This test aims to verify that CLI case selection precedes model history checks.

        Test ID: EC39
        Given: Cases with histories ten and two and a model expecting history two.
        When: Load with case_index one.
        Expect: The second case and its fold three are selected successfully.
        Why: A valid selected case must not be checked against the first case's task.
        """
        other = deepcopy(self.config["data"]["cases"][0])
        other.update(name="other", artifact_path="runs/other", folds=[3])
        other["task"]["history"] = 2
        self.config["data"]["cases"].append(other)
        self.config["model"]["parameters"]["history"] = 2
        self.path.write_text(json.dumps(self.config))
        resolved = load_experiment(self.path, case_index=1)
        self.assertEqual(
            (resolved["run"]["case"], resolved["run"]["fold"]), ("other", 3)
        )

    def test_case_index_does_not_replace_explicit_incompatible_fold(self):
        """This test aims to verify that CLI case selection preserves explicit fold intent.

        Test ID: EC40
        Given: An explicit run fold one and a selected case declaring only fold zero.
        When: Load with case_index zero.
        Expect: A ValueError reports that run.fold is not selected by the case.
        Why: Case selection must not silently choose a different membership.
        """
        self.config["run"]["fold"] = 1
        self.path.write_text(json.dumps(self.config))
        with self.assertRaisesRegex(ValueError, "run.fold.*not selected"):
            load_experiment(self.path, case_index=0)

    def test_selected_case_revalidates_mutated_fold(self):
        """This test aims to verify that selected_case rejects an incompatible changed fold.

        Test ID: EC41
        Given: Resolved settings changed to select fold four outside case.folds.
        When: Obtain the selected case for execution.
        Expect: A ValueError identifies the incompatible run.fold.
        Why: Programmatic orchestration must obey the same membership declaration.
        """
        settings = self.load()
        settings["run"]["fold"] = 4
        with self.assertRaisesRegex(ValueError, "run.fold.*not selected"):
            selected_case(settings)

    def test_case_index_requires_valid_integer(self):
        """This test aims to verify that case_index denotes one declared case.

        Test ID: EC42
        Given: Negative, boolean, noninteger and out-of-range case indices.
        When: Load the experiment with each index.
        Expect: Each raises an error naming case_index.
        Why: Invalid selections must not index a different problem implicitly.
        """
        self.path.write_text(json.dumps(self.config))
        for value in (-1, True, 0.5, 1):
            with self.subTest(case_index=value):
                with self.assertRaisesRegex((TypeError, ValueError), "case_index"):
                    load_experiment(self.path, case_index=value)

    def test_execution_loader_controls_are_retained(self):
        """This test aims to verify that resolved execution settings retain batching controls.

        Test ID: EC43
        Given: Pinned memory, persistent workers, prefetch three and a supported context.
        When: Load the experiment.
        Expect: All four controls retain their explicit values.
        Why: The runner must receive the user's memory and worker choices.
        """
        controls = dict(
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=3,
            multiprocessing_context=multiprocessing.get_all_start_methods()[0],
        )
        self.config["execution"].update(controls)
        execution = self.load()["execution"]
        self.assertEqual({key: execution[key] for key in controls}, controls)

    def test_pin_memory_requires_boolean(self):
        """This test aims to verify that pin_memory is an explicit boolean.

        Test ID: EC44
        Given: Numeric, string and null pin_memory values.
        When: Load each experiment.
        Expect: Each raises a TypeError naming pin_memory.
        Why: Truthy values must not silently enable host-memory pinning.
        """
        for value in (1, "true", None):
            with self.subTest(pin_memory=value):
                self.config["execution"]["pin_memory"] = value
                with self.assertRaisesRegex(TypeError, "pin_memory"):
                    self.load()

    def test_persistent_workers_require_boolean_or_none(self):
        """This test aims to verify that persistent_workers distinguishes a boolean from its default.

        Test ID: EC45
        Given: Numeric and string persistent_workers values.
        When: Load each experiment.
        Expect: Each raises a TypeError naming persistent_workers.
        Why: Persistence controls worker lifetime and needs an unambiguous choice.
        """
        for value in (1, "true"):
            with self.subTest(persistent_workers=value):
                self.config["execution"]["persistent_workers"] = value
                with self.assertRaisesRegex(TypeError, "persistent_workers"):
                    self.load()

    def test_persistent_workers_require_processes(self):
        """This test aims to verify that persistent workers require a positive worker count.

        Test ID: EC46
        Given: workers zero and persistent_workers true.
        When: Load the experiment.
        Expect: A ValueError identifies the unsupported worker combination.
        Why: A synchronous loader has no worker processes to retain.
        """
        self.config["execution"].update(workers=0, persistent_workers=True)
        with self.assertRaisesRegex(ValueError, "persistent_workers requires"):
            self.load()

    def test_prefetch_factor_requires_positive_integer(self):
        """This test aims to verify that prefetch_factor is a positive batch count.

        Test ID: EC47
        Given: Zero, negative, boolean and noninteger prefetch values.
        When: Load each experiment.
        Expect: Each raises an error naming prefetch_factor.
        Why: Worker read-ahead memory must have a valid explicit bound.
        """
        for value in (0, -1, True, 1.5):
            with self.subTest(prefetch_factor=value):
                self.config["execution"]["prefetch_factor"] = value
                with self.assertRaisesRegex((TypeError, ValueError), "prefetch_factor"):
                    self.load()

    def test_context_requires_available_method(self):
        """This test aims to verify that execution context names an available start method.

        Test ID: EC48
        Given: An unsupported multiprocessing context name.
        When: Load the experiment.
        Expect: A ValueError names multiprocessing_context.
        Why: Unsupported process methods must fail before workers are launched.
        """
        self.config["execution"]["multiprocessing_context"] = "missing-context"
        with self.assertRaisesRegex(
            ValueError, "multiprocessing_context is not available"
        ):
            self.load()

    def test_context_requires_workers(self):
        """This test aims to verify that an explicit process context requires worker processes.

        Test ID: EC49
        Given: workers zero with an available multiprocessing context.
        When: Load the experiment.
        Expect: A ValueError names the context and worker requirement.
        Why: A synchronous loader must not silently ignore process settings.
        """
        self.config["execution"].update(
            workers=0,
            multiprocessing_context=multiprocessing.get_all_start_methods()[0],
        )
        with self.assertRaisesRegex(ValueError, "multiprocessing_context requires"):
            self.load()

    def test_context_requires_string_or_none(self):
        """This test aims to verify that the process context uses a string name or default None.

        Test ID: EC50
        Given: Boolean and integer multiprocessing context values.
        When: Load each experiment.
        Expect: Each raises a TypeError naming multiprocessing_context.
        Why: A truthy value cannot identify a reproducible worker start method.
        """
        for value in (True, 1):
            with self.subTest(multiprocessing_context=value):
                self.config["execution"]["multiprocessing_context"] = value
                with self.assertRaisesRegex(TypeError, "multiprocessing_context"):
                    self.load()

    def test_artifacts_cannot_overlap_another_cases_raw_well_data(self):
        """This test aims to verify that each output path is separated from every raw Well source.

        Test ID: EC51
        Given: Generated output paths equal to, inside or containing a different case's raw Well root.
        When: Load each mixed-source experiment.
        Expect: Each configuration is rejected with both case names before files are written.
        Why: Generating another problem must never modify a declared external source tree.
        """
        self.config["data"]["cases"].append(self.well_case())
        self.config["pretraining"]["enabled"] = False
        for path in ("raw/well", "raw/well/generated", "raw"):
            with self.subTest(artifact_path=path):
                self.config["data"]["cases"][0]["artifact_path"] = path
                with self.assertRaisesRegex(ValueError, "diffusion.*overlap.*well"):
                    self.load()
        self.assertFalse((self.path.parent / "raw").exists())

    def test_artifact_symlink_cannot_alias_another_raw_well_root(self):
        """This test aims to verify that cross-case raw-path protection resolves symlink aliases.

        Test ID: EC52
        Given: A generated artifact directory through a symlink into another case's raw Well root.
        When: Load the mixed-source experiment.
        Expect: A ValueError identifies the cross-case overlap and the output child remains absent.
        Why: Different path spellings must not bypass raw source isolation.
        """
        raw = self.path.parent / "raw/well"
        raw.mkdir(parents=True)
        alias = self.path.parent / "alias"
        alias.symlink_to(raw, target_is_directory=True)
        self.config["data"]["cases"].append(self.well_case())
        self.config["pretraining"]["enabled"] = False
        self.config["data"]["cases"][0]["artifact_path"] = "alias/generated"
        with self.assertRaisesRegex(ValueError, "diffusion.*overlap.*well"):
            self.load()
        self.assertFalse((raw / "generated").exists())

    def test_explicit_training_window_policy_is_saved(self):
        """This test aims to verify that resolved settings retain the training window policy.

        Test ID: EC53
        Given: Fifty selected frames, history ten, rollout length ten and stride three.
        When: Load the experiment and load its resolved settings again.
        Expect: Both loads retain rollout_steps ten and window_stride three.
        Why: Workers and resume verification must use the exact requested window starts.
        """
        self.config["training"].update(rollout_steps=10, window_stride=3)
        settings = self.load()
        self.assertEqual(settings["training"]["rollout_steps"], 10)
        self.assertEqual(settings["training"]["window_stride"], 3)
        self.assertEqual(self.load(settings), settings)

    def test_training_rollout_length_requires_positive_integer_or_none(self):
        """This test aims to verify that training rollout length rejects unusable horizons.

        Test ID: EC54
        Given: Rollout lengths zero, negative one, true, 1.5 and the string ten.
        When: Load each experiment.
        Expect: Each fails with an error naming training.rollout_steps.
        Why: Every training window must predict a positive integral number of frames.
        """
        for value in (0, -1, True, 1.5, "10"):
            with self.subTest(rollout_steps=value):
                self.config["training"]["rollout_steps"] = value
                with self.assertRaisesRegex(
                    (TypeError, ValueError), "training.rollout_steps"
                ):
                    self.load()

    def test_training_window_stride_requires_positive_integer(self):
        """This test aims to verify that training window stride rejects invalid starts.

        Test ID: EC55
        Given: Strides zero, negative one, true, 1.5 and None.
        When: Load each experiment.
        Expect: Each fails with an error naming training.window_stride.
        Why: A deterministic window sequence needs a positive integral start increment.
        """
        for value in (0, -1, True, 1.5, None):
            with self.subTest(window_stride=value):
                self.config["training"]["window_stride"] = value
                with self.assertRaisesRegex(
                    (TypeError, ValueError), "training.window_stride"
                ):
                    self.load()

    def test_training_rollout_may_equal_all_remaining_frames(self):
        """This test aims to verify that a full-prefix training horizon remains valid.

        Test ID: EC56
        Given: Fifty selected frames, history ten and rollout length forty.
        When: Load the experiment.
        Expect: The explicit forty-step horizon is retained.
        Why: Configurable windows must still support one complete trajectory forecast.
        """
        self.config["training"]["rollout_steps"] = 40
        self.assertEqual(self.load()["training"]["rollout_steps"], 40)

    def test_training_rollout_must_fit_every_declared_case(self):
        """This test aims to verify that every case can supply the shared training horizon.

        Test ID: EC57
        Given: Selected diffusion has forty targets and an unselected Well case has five.
        When: Load a global ten-step training horizon with pretraining disabled.
        Expect: A ValueError names the Well case and its available five frames.
        Why: A campaign must reject incompatible later cases before starting any source work.
        """
        case = self.well_case()
        case["task"]["frames"] = 15
        self.config["data"]["cases"].append(case)
        self.config["pretraining"]["enabled"] = False
        self.config["training"]["rollout_steps"] = 10
        with self.assertRaisesRegex(
            ValueError, "training.rollout_steps.*well.*\\(5\\)"
        ):
            self.load()
        self.assertFalse((self.path.parent / "raw").exists())

    def test_comparison_rollout_must_fit_every_declared_case(self):
        """This test aims to verify that comparison loading validates training horizon capacity.

        Test ID: EC58
        Given: A model comparison with fifty frames, history ten and rollout forty-one.
        When: Load its configuration without preparing data.
        Expect: A ValueError identifies diffusion and its forty available target frames.
        Why: Comparison campaigns must enforce the same window contract as single-model runs.
        """
        model = self.config.pop("model")
        self.config["models"] = {model["model"]: model["parameters"]}
        self.config["visualization"] = {"trajectories_per_role": 1}
        self.config["training"]["rollout_steps"] = 41
        self.path.write_text(json.dumps(self.config))
        with self.assertRaisesRegex(
            ValueError, "training.rollout_steps.*diffusion.*\\(40\\)"
        ):
            load_comparison(self.path)


if __name__ == "__main__":
    unittest.main()
