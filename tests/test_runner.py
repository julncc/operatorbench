"""Check case selection and the single-node experiment runner."""

from operatorbench import runner
from operatorbench.experiments import (
    comparisons,
    execution,
    run_models,
    runtime,
    workers,
)

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import MagicMock, patch

import torch
from lightning.fabric.plugins.environments import LightningEnvironment
from lightning.pytorch.strategies import DDPStrategy

from operatorbench.experiments.experiment_files import create_run
from operatorbench.experiments.runtime import (
    _check_coordinator_environment,
    _check_devices,
    _preparation_lock,
    _run_lock,
    _worker_environment,
)
from operatorbench.experiments.run_models import _checkpoint
from operatorbench.experiments.execution import _settings, run_experiment
from operatorbench.experiments.workers import _strategy, _trainer

EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "single_experiment.json"


def small_config(root, model="fno"):
    config = json.loads(EXAMPLE.read_text())
    config["data"]["workers"] = 1
    config["data"]["cases"][0]["split"]["n_splits"] = 3
    case = config["data"]["cases"][0]
    case["artifact_path"] = str(root / "diffusion")
    case["source"]["n_records"] = 6
    case["source"]["parameters"].update({"N": 8, "T": 4, "dt": 0.01})
    second = deepcopy(case)
    second["name"] = "second"
    second["artifact_path"] = str(root / "second")
    second["source"]["source_id"] = "second-source"
    config["data"]["cases"].append(second)
    for item in config["data"]["cases"]:
        item["task"].update({"history": 2, "frames": 4})
    if model == "fno":
        config["model"] = {
            "model": "fno",
            "parameters": {
                "in_channels": 2,
                "out_channels": 1,
                "hidden_channels": 4,
                "n_modes": [4, 4],
                "n_layers": 1,
            },
        }
        config["pretraining"] = {"enabled": False, "epochs": 1, "learning_rate": 0.001}
    else:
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
        config["pretraining"] = {"enabled": True, "epochs": 1, "learning_rate": 0.001}
    config["training"].update({"epochs": 1, "batch_size": 1, "scheduler_step": 1})
    config["execution"] = {
        "accelerator": "cpu",
        "devices": 1,
        "strategy": "auto",
        "workers": 0,
    }
    config["run"]["name"] = "small-run"
    config["run"]["test_checkpoint"] = "last"
    return config


def campaign_config(single):
    """Build a campaign around the single-model test fixture."""
    config = deepcopy(single)
    model = config.pop("model")
    config["models"] = {model["model"]: model["parameters"]}
    config["visualization"] = {"trajectories_per_role": 1}
    return config


class CheckpointScopeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.current = self.root / "problem-a" / "runs" / "lsno-fold-0"
        self.other = self.root / "problem-b" / "runs" / "lsno-fold-0"
        (self.current / "checkpoints").mkdir(parents=True)
        (self.other / "checkpoints").mkdir(parents=True)
        self.other_checkpoint = self.other / "checkpoints" / "last.ckpt"
        self.other_checkpoint.touch()
        self.trainer = MagicMock()
        self.settings = {"pretraining": {"enabled": False}}

    def fit(self, *, resume):
        with (
            patch.object(workers, "_trainer", return_value=self.trainer),
            patch.object(workers, "_joint_module", return_value=object()),
            patch.object(workers, "_data_module", return_value=object()),
        ):
            workers._fit_worker(self.settings, object(), object(), self.current, resume)
        return self.trainer.fit.call_args.kwargs["ckpt_path"]

    def test_fresh_training_does_not_load_local_checkpoint(self):
        """This test aims to verify that a fresh fit does not load a saved joint checkpoint.

        Test ID: RU40
        Given: The selected run contains a joint-training checkpoint.
        When: Start joint training without resume.
        Expect: Lightning receives no checkpoint path.
        Why: Existing weights must never be loaded into a fresh training run.
        """
        (self.current / "checkpoints" / "last.ckpt").touch()
        self.assertIsNone(self.fit(resume=False))

    def test_resume_does_not_search_other_problem_for_checkpoint(self):
        """This test aims to verify that resume ignores a different problem's checkpoint.

        Test ID: RU41
        Given: Problem B has a checkpoint and problem A has none.
        When: Resume problem A's joint training.
        Expect: Lightning receives no checkpoint path.
        Why: A missing local checkpoint must not cause a search in another problem.
        """
        self.assertIsNone(self.fit(resume=True))

    def test_resume_loads_only_current_run_checkpoint(self):
        """This test aims to verify that resume selects the current run's checkpoint.

        Test ID: RU42
        Given: Both the selected run and a different problem have checkpoints.
        When: Resume the selected run.
        Expect: Lightning receives the selected run's last.ckpt path.
        Why: Checkpoint ownership follows the problem, model and fold directory.
        """
        checkpoint = self.current / "checkpoints" / "last.ckpt"
        checkpoint.touch()
        self.assertEqual(self.fit(resume=True), str(checkpoint))

    def test_resume_rejects_checkpoint_linked_to_another_run(self):
        """This test aims to verify that resume rejects a link to another run's checkpoint.

        Test ID: RU43
        Given: The current last.ckpt links to a different problem's checkpoint.
        When: Resume the current run.
        Expect: ValueError identifies the checkpoint directory boundary.
        Why: A local-looking link must not load another problem's weights.
        """
        (self.current / "checkpoints" / "last.ckpt").symlink_to(self.other_checkpoint)
        with self.assertRaisesRegex(ValueError, "own stage directory"):
            self.fit(resume=True)

    def test_resume_accepts_checkpoint_link_within_current_stage(self):
        """This test aims to verify that resume accepts a checkpoint link within its own stage.

        Test ID: RU44
        Given: last.ckpt links to another checkpoint in the same checkpoints directory.
        When: Resume the current run.
        Expect: Lightning receives the local last.ckpt path.
        Why: Local checkpoint links may identify the same run's saved weights.
        """
        checkpoint_dir = self.current / "checkpoints"
        (checkpoint_dir / "epoch.ckpt").touch()
        (checkpoint_dir / "last.ckpt").symlink_to("epoch.ckpt")
        self.assertEqual(self.fit(resume=True), str(checkpoint_dir / "last.ckpt"))

    def test_best_checkpoint_rejects_link_to_another_run(self):
        """This test aims to verify that evaluation rejects a best-checkpoint link to another run.

        Test ID: RU45
        Given: The current best-epoch file links to a different problem's checkpoint.
        When: Select the best checkpoint for evaluation.
        Expect: ValueError identifies the checkpoint directory boundary.
        Why: Test plots and metrics must not use another run's weights.
        """
        (self.current / "checkpoints" / "best-epoch=001.ckpt").symlink_to(
            self.other_checkpoint
        )
        with self.assertRaisesRegex(ValueError, "own stage directory"):
            _checkpoint({"run": {"test_checkpoint": "best"}}, self.current)

    def test_pretraining_rejects_link_to_another_run(self):
        """This test aims to verify that joint training rejects a pretraining link to another run.

        Test ID: RU46
        Given: The current transport checkpoint links to another problem's checkpoint.
        When: Load the pretrained transport for joint training.
        Expect: ValueError occurs before any checkpoint is read.
        Why: Pretraining weights must come from the selected run's own stage.
        """
        stage = self.current / "pretraining" / "checkpoints"
        stage.mkdir(parents=True)
        (stage / "last.ckpt").symlink_to(self.other_checkpoint)
        with (
            patch.object(run_models, "_pretraining_module"),
            patch.object(run_models.torch, "load") as load,
        ):
            with self.assertRaisesRegex(ValueError, "own stage directory"):
                run_models._joint_model(
                    {"pretraining": {"enabled": True}}, object(), self.current
                )
        load.assert_not_called()

    def test_pretraining_resume_does_not_load_joint_checkpoint(self):
        """This test aims to verify that pretraining resume ignores the joint checkpoint.

        Test ID: RU48
        Given: The same run has a joint checkpoint but no pretraining checkpoint.
        When: Resume transport pretraining.
        Expect: Lightning receives no checkpoint path.
        Why: Transport pretraining and joint training have separate optimizer states.
        """
        (self.current / "checkpoints" / "last.ckpt").touch()
        settings = {
            "pretraining": {"epochs": 1},
            "training": {"epochs": 1},
            "execution": {"accelerator": "cpu", "devices": 1, "strategy": "auto"},
        }
        with (
            patch.object(workers, "make_pretrainer", return_value=self.trainer),
            patch.object(workers, "_logger"),
            patch.object(workers, "_pretraining_module", return_value=object()),
            patch.object(workers, "_data_module", return_value=object()),
        ):
            workers._pretrain_worker(settings, object(), object(), self.current, True)
        self.assertIsNone(self.trainer.fit.call_args.kwargs["ckpt_path"])

    def test_pretraining_rejects_linked_stage_from_another_run(self):
        """This test aims to verify that pretraining cannot follow an unrelated stage directory.

        Test ID: RU50
        Given: The selected run's pretraining directory links to another problem's stage.
        When: Load the pretrained transport for joint training.
        Expect: ValueError occurs before any checkpoint is read.
        Why: The pretraining directory itself must stay inside the selected run.
        """
        other_stage = self.other / "pretraining" / "checkpoints"
        other_stage.mkdir(parents=True)
        (other_stage / "last.ckpt").touch()
        (self.current / "pretraining").symlink_to(self.other / "pretraining")
        with (
            patch.object(run_models, "_pretraining_module"),
            patch.object(run_models.torch, "load") as load,
        ):
            with self.assertRaisesRegex(ValueError, "own stage directory"):
                run_models._joint_model(
                    {"pretraining": {"enabled": True}}, object(), self.current
                )
        load.assert_not_called()

    def test_prediction_rejects_checkpoint_from_another_run(self):
        """This test aims to verify that prediction rejects an explicitly unrelated checkpoint.

        Test ID: RU49
        Given: A selected problem A run and a checkpoint from problem B.
        When: Load a prediction model with problem B's checkpoint path.
        Expect: ValueError occurs before reading checkpoint weights.
        Why: Inspection and comparison figures must use the selected model's weights.
        """
        with (
            patch.object(run_models, "_model", return_value=object()),
            patch.object(run_models, "_joint_module", return_value=object()),
            patch.object(run_models.torch, "load") as load,
        ):
            with self.assertRaisesRegex(ValueError, "selected run"):
                run_models._prediction_model(
                    {}, object(), self.current, checkpoint_path=self.other_checkpoint
                )
        load.assert_not_called()

    def test_saved_run_directory_must_match_configuration(self):
        """This test aims to verify that a saved run is read from its configured directory.

        Test ID: RU47
        Given: A configuration for problem A and an unrelated problem B directory.
        When: Check the directory used to load that saved run.
        Expect: ValueError identifies the expected problem A run directory.
        Why: A copied run configuration must not redirect workers to a different problem.
        """
        settings = small_config(self.root)
        settings["data"]["cases"][0]["artifact_path"] = str(self.root / "problem-a")
        settings["run"].update({"name": "lsno-fold-0", "fold": 0})
        with self.assertRaisesRegex(ValueError, "run directory must match"):
            runtime._check_run_directory(settings, self.other)

    def test_saved_run_alias_must_match_configured_run_name(self):
        """This test aims to verify that a linked run cannot masquerade as another fold.

        Test ID: RU51
        Given: A fold-zero directory links to a fold-one run in the same problem.
        When: Check the linked path against the fold-one run's configuration.
        Expect: ValueError reports that the directory does not match.
        Why: A link to another fold must not hide the checkpoint's run identity.
        """
        fold_one = self.root / "problem-a" / "runs" / "lsno-fold-1"
        fold_one.mkdir(parents=True)
        alias = self.root / "problem-a" / "runs" / "alias-fold-0"
        alias.symlink_to(fold_one)
        settings = small_config(self.root)
        settings["data"]["cases"][0]["artifact_path"] = str(self.root / "problem-a")
        settings["run"].update({"name": "lsno-fold-1", "fold": 0})
        with self.assertRaisesRegex(ValueError, "run directory must match"):
            runtime._check_run_directory(settings, alias)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = self.root / "experiment.json"
        self.config = small_config(self.root)
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.config))

    def write_campaign(self):
        self.path.write_text(json.dumps(campaign_config(self.config)))

    def test_index_selects_case_in_configuration_order(self):
        """This test aims to verify that case index selects the corresponding configured problem.

        Test ID: RU01
        Given: Cases diffusion and second in that order.
        When: Resolve case index one.
        Expect: The selected run case is second.
        Why: Independent SLURM tasks need a deterministic mapping from integer to problem.
        """
        self.assertEqual(_settings(self.path, 1)["run"]["case"], "second")

    def test_invalid_case_index_is_rejected(self):
        """This test aims to verify that case indices must lie inside the case list.

        Test ID: RU02
        Given: A configuration containing two cases.
        When: Resolve indices negative one and two.
        Expect: Both raise ValueError before data generation.
        Why: An array task must not silently select an unintended problem.
        """
        for index in (-1, 2):
            with (
                self.subTest(index=index),
                self.assertRaisesRegex(ValueError, "case_index"),
            ):
                _settings(self.path, index)
        self.assertFalse((self.root / "diffusion").exists())

    def test_boolean_case_index_is_rejected(self):
        """This test aims to verify that a boolean is not accepted as a case index.

        Test ID: RU03
        Given: True as the requested case index.
        When: Resolve the configuration.
        Expect: TypeError identifies case_index.
        Why: True must not silently select the second problem.
        """
        with self.assertRaisesRegex(TypeError, "case_index"):
            _settings(self.path, True)

    def test_allocation_task_count_does_not_create_local_ranks(self):
        """This test aims to verify that distributed workers retain SLURM allocation variables.

        Test ID: RU04
        Given: A notebook allocation with SLURM_NTASKS=52 and one coordinator.
        When: Build the local worker environment.
        Expect: SLURM_NTASKS is present in both worker and coordinator environments.
        Why: Distributed workers may need scheduler information for diagnostics and configuration.
        """
        with patch.dict(os.environ, {"SLURM_NTASKS": "52"}, clear=True):
            env = _worker_environment(single_device=False)
            self.assertEqual(env["SLURM_NTASKS"], "52")
            self.assertEqual(os.environ["SLURM_NTASKS"], "52")

    def test_slurm_multiple_tasks_can_select_separate_cases(self):
        """This test aims to verify that multiple SLURM tasks can act as coordinators.

        Test ID: RU05
        Given: A SLURM step with eight tasks and no distributed rank variables.
        When: Check the coordinator environment.
        Expect: The environment is accepted.
        Why: Different tasks may run different case indices on separate nodes.
        """
        with patch.dict(os.environ, {"SLURM_STEP_NUM_TASKS": "8"}, clear=True):
            self.assertIsNone(_check_coordinator_environment())

    def test_externally_launched_distributed_rank_is_rejected(self):
        """This test aims to verify that the coordinator rejects externally launched ranks.

        Test ID: RU06
        Given: An existing LOCAL_RANK environment variable.
        When: Check the coordinator environment.
        Expect: A ValueError requests one coordinator per case.
        Why: Lightning workers must not each launch a separate experiment.
        """
        with patch.dict(os.environ, {"LOCAL_RANK": "1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "one coordinator"):
                _check_coordinator_environment()

    def test_coordinator_lock_rejects_concurrent_resume(self):
        """This test aims to verify that only one coordinator can own an existing run.

        Test ID: RU07
        Given: A run directory already locked by one coordinator.
        When: A second coordinator attempts to acquire the lock.
        Expect: A RuntimeError reports that the run is in use.
        Why: Concurrent resume attempts must not update the same checkpoints.
        """
        with _run_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, "another coordinator"):
                with _run_lock(self.root):
                    pass

    def test_best_checkpoint_requires_unambiguous_file(self):
        """This test aims to verify that best checkpoint selection rejects ambiguity.

        Test ID: RU08
        Given: Two best-epoch checkpoint files in one run.
        When: Select the best checkpoint.
        Expect: A ValueError reports that two files were found.
        Why: Evaluation must not guess which checkpoint represents the best epoch.
        """
        directory = self.root / "checkpoints"
        directory.mkdir()
        (directory / "best-epoch=001.ckpt").touch()
        (directory / "best-epoch=002.ckpt").touch()
        settings = _settings(self.path, 0)
        settings["run"]["test_checkpoint"] = "best"
        with self.assertRaisesRegex(ValueError, "found 2"):
            _checkpoint(settings, self.root)

    def test_full_fno_run_selects_only_requested_case(self):
        """This test aims to verify that a complete FNO run uses the indexed case.

        Test ID: RU09
        Given: Two generated cases and one CPU training epoch.
        When: Run case index one through generation, training and testing.
        Expect: Only the second case is generated, with saved status, metrics and checkpoints.
        Why: One array task must execute only its assigned problem end to end.
        """
        directory = run_experiment(self.path, 1)
        self.assertFalse((self.root / "diffusion").exists())
        self.assertEqual(directory, self.root / "second" / "runs" / "small-run")
        metadata = json.loads((directory / "run.json").read_text())
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["case"], "second")
        self.assertTrue((directory / "checkpoints" / "last.ckpt").is_file())
        self.assertEqual(
            len(list((directory / "checkpoints").glob("best-epoch=*.ckpt"))), 1
        )
        metric_files = list((directory / "metrics").glob("version_*/metrics.csv"))
        self.assertTrue(any("train/loss" in file.read_text() for file in metric_files))
        self.assertTrue(
            any("val/relative_l2_full" in file.read_text() for file in metric_files)
        )
        result = json.loads((directory / "result.json").read_text())
        self.assertEqual(result["checkpoint"], "checkpoints/last.ckpt")
        self.assertIn("test/relative_l2_full", result["test"])

    def test_lsno_pretraining_and_joint_training_finish(self):
        """This test aims to verify that LSNO pretraining is handed to joint training.

        Test ID: RU10
        Given: A small LSNO and one epoch for each stage.
        When: Run the first case through pretraining, joint training and testing.
        Expect: Pretraining and run statuses are completed with separate checkpoints.
        Why: The trained warp must be available to the joint training stage.
        """
        self.config = small_config(self.root, model="lsno")
        self.write()
        directory = run_experiment(self.path, 0)
        pretraining = directory / "pretraining"
        self.assertEqual(
            json.loads((pretraining / "run.json").read_text())["status"], "completed"
        )
        self.assertTrue((pretraining / "checkpoints" / "last.ckpt").is_file())
        self.assertTrue((directory / "checkpoints" / "last.ckpt").is_file())
        self.assertEqual(
            json.loads((directory / "run.json").read_text())["status"], "completed"
        )

    def test_cli_runs_all_cases_when_index_is_omitted(self):
        """This test aims to verify that the command line runs all cases without an index.

        Test ID: RU11
        Given: A command containing an experiment path but no case index.
        When: Run the command-line entry point.
        Expect: The all-cases runner receives the experiment path.
        Why: A user can run the whole campaign without specifying a problem.
        """
        with patch.object(sys, "argv", ["operatorbench.runner", str(self.path)]):
            with patch.object(
                comparisons, "run_all_comparisons", return_value=[]
            ) as run:
                runner.main()
        run.assert_called_once_with(str(self.path), resume=False, source_revisions=None)

    def test_all_cases_are_run_in_configuration_order(self):
        """This test aims to verify that all configured cases are passed to the runner.

        Test ID: RU31
        Given: Two configured cases and no selected run case.
        When: Run the complete comparison campaign.
        Expect: The runner receives indices zero and one in order.
        Why: Every problem must receive its own comparison.
        """
        del self.config["run"]["case"]
        self.write_campaign()
        with patch.object(
            comparisons, "run_comparison", return_value=Path("output")
        ) as run:
            comparisons.run_all_comparisons(self.path)
        self.assertEqual([call.args[1] for call in run.call_args_list], [0, 1])

    def test_resume_starts_unfinished_cases_with_saved_revisions(self):
        """This test aims to verify that resume also starts cases not yet reached.

        Test ID: RU32
        Given: The first case has a saved plan with source revisions and the second has not started.
        When: Resume the complete comparison campaign.
        Expect: The first case resumes and the second starts with the saved revisions.
        Why: An interrupted multi-problem run must continue without losing provenance.
        """
        directory = self.root / "diffusion" / "comparisons" / "small-run"
        self.write_campaign()
        directory.mkdir(parents=True)
        revisions = {"datum": "revision", "operatorbench": "revision"}
        (directory / "plan.json").write_text(
            json.dumps({"source_revisions": revisions})
        )
        with patch.object(
            comparisons, "run_comparison", return_value=Path("output")
        ) as run:
            comparisons.run_all_comparisons(self.path, resume=True)
        self.assertEqual(
            run.call_args_list[0].kwargs, {"resume": True, "source_revisions": None}
        )
        self.assertEqual(
            run.call_args_list[1].kwargs,
            {"resume": False, "source_revisions": revisions},
        )

    def test_all_case_run_rejects_existing_comparison_before_starting(self):
        """This test aims to verify that a new campaign checks all case destinations first.

        Test ID: RU33
        Given: The second case already has a comparison directory.
        When: Start a new campaign without resume.
        Expect: The runner raises an error before starting either case.
        Why: Existing results must not be overwritten after earlier cases finish training.
        """
        (self.root / "second" / "comparisons" / "small-run").mkdir(parents=True)
        self.write_campaign()
        with patch.object(comparisons, "run_comparison") as run:
            with self.assertRaises(FileExistsError):
                comparisons.run_all_comparisons(self.path)
        run.assert_not_called()

    def test_all_case_resume_requires_an_existing_comparison(self):
        """This test aims to verify that resume requires a previously started campaign.

        Test ID: RU34
        Given: A configuration for which no comparison directory exists.
        When: Resume the complete campaign.
        Expect: A FileNotFoundError is raised.
        Why: Resume should not silently start an unrelated new campaign.
        """
        self.write_campaign()
        with self.assertRaisesRegex(FileNotFoundError, "no existing comparisons"):
            comparisons.run_all_comparisons(self.path, resume=True)

    def test_all_case_resume_rejects_inconsistent_revisions(self):
        """This test aims to verify that resumed cases share source revisions.

        Test ID: RU35
        Given: Two existing case plans recording different source revisions.
        When: Resume the complete campaign.
        Expect: A ValueError identifies the inconsistent revisions.
        Why: One campaign should not mix different source versions silently.
        """
        self.write_campaign()
        for case, revision in (("diffusion", "a"), ("second", "b")):
            directory = self.root / case / "comparisons" / "small-run"
            directory.mkdir(parents=True)
            (directory / "plan.json").write_text(
                json.dumps({"source_revisions": revision})
            )
        with self.assertRaisesRegex(ValueError, "different source revisions"):
            comparisons.run_all_comparisons(self.path, resume=True)

    def test_all_case_run_rejects_changed_configuration(self):
        """This test aims to verify that changing the configuration stops the campaign.

        Test ID: RU36
        Given: A two-case campaign whose configuration changes after the first case.
        When: The runner moves to the second case.
        Expect: It raises an error before starting the second case.
        Why: All problems in a campaign must use the same configured settings.
        """
        self.write_campaign()

        def change_config(*args, **kwargs):
            self.config["run"]["seed"] += 1
            self.write_campaign()
            return Path("output")

        with patch.object(
            comparisons, "run_comparison", side_effect=change_config
        ) as run:
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                comparisons.run_all_comparisons(self.path)
        self.assertEqual(run.call_count, 1)

    def test_two_cpu_workers_train_with_slurm_allocation_variables(self):
        """This test aims to verify that a SLURM allocation can launch local distributed workers.

        Test ID: RU12
        Given: Two CPU workers and SLURM_NTASKS=52 in a one-case coordinator.
        When: Generate, train and test one FNO case with Lightning DDP.
        Expect: The run completes and saves the final checkpoint and test metric.
        Why: Allocation task counts must not prevent local multi-device training.
        """
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", 0))
            except PermissionError:
                self.skipTest("local networking is unavailable")
        self.config["execution"].update({"devices": 2, "strategy": "ddp"})
        self.write()
        environment = {
            "SLURM_NTASKS": "52",
            "SLURM_NTASKS_PER_NODE": "52",
            "SLURM_JOB_NAME": "test-allocation",
            "SLURM_PROCID": "7",
            "SLURM_NODEID": "7",
            "SLURM_NNODES": "8",
            "SLURM_NODELIST": "unreachable-slurm-node",
        }
        with patch.dict(os.environ, environment):
            directory = run_experiment(self.path, 0)
        self.assertTrue((directory / "checkpoints" / "last.ckpt").is_file())
        result = json.loads((directory / "result.json").read_text())
        self.assertIn("test/relative_l2_full", result["test"])

    def test_resume_after_interrupted_evaluation(self):
        """This test aims to verify that a failed evaluation can resume from the saved checkpoint.

        Test ID: RU13
        Given: An FNO run interrupted after its training checkpoint is saved.
        When: Resume with the same settings and data.
        Expect: The run completes with its saved checkpoint and test result.
        Why: An interrupted long run should not have to repeat completed training.
        """
        launch = execution._launch

        def interrupted(directory, stage, **kwargs):
            if stage == "test":
                raise RuntimeError("simulated interruption")
            return launch(directory, stage, **kwargs)

        with patch(
            "operatorbench.experiments.execution._launch", side_effect=interrupted
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                run_experiment(self.path, 0)
        directory = self.root / "diffusion" / "runs" / "small-run"
        self.assertEqual(
            json.loads((directory / "run.json").read_text())["status"], "failed"
        )
        resumed = run_experiment(self.path, 0, resume=True)
        self.assertEqual(
            json.loads((resumed / "run.json").read_text())["status"], "completed"
        )
        self.assertTrue((resumed / "result.json").is_file())

    def test_normalized_resume_reuses_saved_statistics(self):
        """This test aims to verify that normalized resume reuses its saved statistics.

        Test ID: RU53
        Given: A normalized run interrupted after its training checkpoint was saved.
        When: Resume the run with fitting replaced by an error if called.
        Expect: The run completes and normalization.json is unchanged.
        Why: Resuming must use the original training units instead of refitting them.
        """
        self.config["training"]["normalization"] = "max_abs"
        self.write()
        launch = execution._launch

        def interrupted(directory, stage, **kwargs):
            if stage == "test":
                raise RuntimeError("simulated interruption")
            return launch(directory, stage, **kwargs)

        with patch.object(execution, "_launch", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                run_experiment(self.path, 0)
        directory = self.root / "diffusion" / "runs" / "small-run"
        before = (directory / "normalization.json").read_bytes()
        with patch.object(
            execution,
            "_fit_normalization",
            side_effect=AssertionError("unexpected refit"),
        ):
            resumed = run_experiment(self.path, 0, resume=True)
        self.assertEqual((resumed / "normalization.json").read_bytes(), before)
        self.assertTrue((resumed / "result.json").is_file())

    def test_best_checkpoint_is_selected_for_testing(self):
        """This test aims to verify that the best-validation checkpoint can be selected.

        Test ID: RU14
        Given: A run configured to test the best checkpoint.
        When: Train and evaluate one FNO epoch.
        Expect: The saved result identifies a best-epoch checkpoint.
        Why: Evaluation must use the explicitly requested checkpoint.
        """
        self.config["run"]["test_checkpoint"] = "best"
        self.write()
        directory = run_experiment(self.path, 0)
        result = json.loads((directory / "result.json").read_text())
        self.assertTrue(result["checkpoint"].startswith("checkpoints/best-epoch="))

    def test_two_cpu_workers_complete_lsno_pretraining_and_training(self):
        """This test aims to verify that distributed LSNO training includes pretraining.

        Test ID: RU15
        Given: A small LSNO and two CPU Lightning workers.
        When: Train one pretraining epoch, one joint epoch and test the saved model.
        Expect: Both stages complete with their own checkpoints and the test result.
        Why: Each local rank must receive the pretrained warp before joint training.
        """
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", 0))
            except PermissionError:
                self.skipTest("local networking is unavailable")
        self.config = small_config(self.root, model="lsno")
        self.config["execution"].update({"devices": 2, "strategy": "ddp"})
        self.write()
        directory = run_experiment(self.path, 0)
        self.assertTrue((directory / "pretraining/checkpoints/last.ckpt").is_file())
        self.assertTrue((directory / "checkpoints/last.ckpt").is_file())
        self.assertEqual(
            json.loads((directory / "run.json").read_text())["status"], "completed"
        )

    def test_two_cpu_workers_use_saved_normalization_in_both_stages(self):
        """This test aims to verify that distributed stages use the saved training scale.

        Test ID: RU52
        Given: LSNO with max-absolute scaling and two CPU workers.
        When: Run transport pretraining, joint training and test evaluation.
        Expect: Both checkpoints contain the scale saved in normalization.json.
        Why: All distributed workers and stages must use the same fitted units.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable")
        self.config = small_config(self.root, model="lsno")
        self.config["training"]["normalization"] = "max_abs"
        self.config["execution"].update({"devices": 2, "strategy": "ddp"})
        self.write()
        directory = run_experiment(self.path, 0)
        scale = torch.tensor(
            json.loads((directory / "normalization.json").read_text())["scale"]
        )
        for stage in (
            Path("pretraining/checkpoints/last.ckpt"),
            Path("checkpoints/last.ckpt"),
        ):
            with self.subTest(stage=stage):
                checkpoint = torch.load(
                    directory / stage, map_location="cpu", weights_only=True
                )
                torch.testing.assert_close(
                    checkpoint["state_dict"]["normalization_scale"], scale
                )

    def test_revisions_cannot_change_on_resume(self):
        """This test aims to verify that resume does not silently change recorded revisions.

        Test ID: RU16
        Given: A resume request containing a new Datum source revision.
        When: Start the runner.
        Expect: A ValueError rejects the revision change before loading data.
        Why: Resumed work must retain the source provenance of the original run.
        """
        with self.assertRaisesRegex(ValueError, "cannot be changed"):
            run_experiment(self.path, 0, resume=True, source_revisions={"datum": "new"})

    def test_preparation_lock_serializes_matching_cases(self):
        """This test aims to verify that one preparation cannot be generated concurrently.

        Test ID: RU17
        Given: One task holding the lock for a Datum preparation.
        When: Another task requests the same preparation lock.
        Expect: The second task acquires it only after the first releases it.
        Why: Two array jobs must not generate into the same directory at once.
        """
        attempted, acquired = Event(), Event()
        preparation = self.root / "diffusion"

        def wait_for_lock():
            attempted.set()
            with _preparation_lock(preparation):
                acquired.set()

        with ThreadPoolExecutor(max_workers=1) as pool:
            with _preparation_lock(preparation):
                future = pool.submit(wait_for_lock)
                self.assertTrue(attempted.wait(2))
                self.assertFalse(acquired.wait(0.2))
            future.result(timeout=2)
        self.assertTrue(acquired.is_set())

    def test_command_line_passes_source_revisions(self):
        """This test aims to verify that the command line forwards source revisions.

        Test ID: RU18
        Given: A case index and explicit Datum and operatorbench revisions.
        When: Parse the runner command line.
        Expect: Both revisions are passed to the experiment coordinator.
        Why: Saved provenance should identify the source used by an array job.
        """
        arguments = [
            "runner",
            str(self.path),
            "1",
            "--datum-revision",
            "abc",
            "--operatorbench-revision",
            "def",
        ]
        with (
            patch.object(sys, "argv", arguments),
            patch.object(comparisons, "run_comparison") as run,
        ):
            runner.main()
        run.assert_called_once_with(
            str(self.path),
            1,
            resume=False,
            source_revisions={"datum": "abc", "operatorbench": "def"},
        )

    def test_full_sno_run_finishes(self):
        """This test aims to verify that an SNO case runs through training and testing.

        Test ID: RU19
        Given: A small SNO model and one CPU training epoch.
        When: Run the first configured case.
        Expect: The run completes and saves a test result and final checkpoint.
        Why: The runner must support the shearlet baseline as well as FNO and LSNO.
        """
        self.config["model"] = {
            "model": "sno",
            "parameters": {
                "history": 2,
                "channels_per_frame": 1,
                "grid_size": 8,
                "shears": [],
                "hidden_channels": 4,
                "n_layers": 1,
            },
        }
        self.write()
        directory = run_experiment(self.path, 0)
        self.assertTrue((directory / "checkpoints" / "last.ckpt").is_file())
        self.assertIn(
            "test/relative_l2_full",
            json.loads((directory / "result.json").read_text())["test"],
        )

    def test_nondivisible_role_is_rejected_before_run_creation(self):
        """This test aims to verify that incompatible role counts fail before workers start.

        Test ID: RU20
        Given: Three trajectories in each role and two training devices.
        When: Start the first configured case.
        Expect: The divisibility error is raised before its run directory is created.
        Why: Distributed loaders must not duplicate or drop held-out trajectories.
        """
        self.config["data"]["cases"][0]["source"]["n_records"] = 9
        self.config["execution"].update({"devices": 2, "strategy": "ddp"})
        self.write()
        with self.assertRaisesRegex(ValueError, "not divisible by world_size 2"):
            run_experiment(self.path, 0)
        self.assertFalse((self.root / "diffusion" / "runs" / "small-run").exists())

    def test_worker_rejects_changed_split_before_loading_data(self):
        """This test aims to verify that a worker detects a changed saved split.

        Test ID: RU21
        Given: A run whose split.csv changed after its metadata was saved.
        When: Start a training worker.
        Expect: The worker reports the changed split before loading trajectories.
        Why: Every stage must use the same saved data membership.
        """
        preparation = self.root / "diffusion"
        settings = _settings(self.path, 0)
        case = execution._load_case(settings)
        directory = create_run(
            settings, architecture={"model": "fno"}, data_snapshot=case.snapshot
        )
        (preparation / "split.csv").write_text("changed")
        with patch.object(execution, "_load_case") as load:
            with self.assertRaisesRegex(ValueError, "split.csv"):
                workers._worker("fit", directory)
        load.assert_not_called()

    def test_distributed_trainer_uses_lightning_environment(self):
        """This test aims to verify that local DDP explicitly uses LightningEnvironment.

        Test ID: RU22
        Given: Two CPU workers and inherited SLURM settings for 52 tasks and eight nodes.
        When: Construct the joint training trainer.
        Expect: Its strategy uses LightningEnvironment for a single-node two-worker run.
        Why: An allocation's task counts must not be interpreted as launched GPU ranks.
        """
        self.config["execution"].update({"devices": 2, "strategy": "ddp"})
        self.write()
        settings = _settings(self.path, 0)
        environment = {
            "SLURM_NTASKS": "52",
            "SLURM_NTASKS_PER_NODE": "52",
            "SLURM_NNODES": "8",
            "SLURM_NODELIST": "unreachable-node",
        }
        with patch.dict(os.environ, environment, clear=True):
            trainer = _trainer(settings, self.root)
        self.assertIsInstance(trainer.strategy, DDPStrategy)
        self.assertIsInstance(
            trainer.strategy.cluster_environment, LightningEnvironment
        )
        self.assertEqual(trainer.num_devices, 2)
        self.assertEqual(trainer.num_nodes, 1)

    def test_fork_strategy_keeps_the_requested_start_method(self):
        """This test aims to verify that ddp_fork retains its requested start method.

        Test ID: RU23
        Given: A two-device execution request with strategy ddp_fork.
        When: Construct the distributed strategy.
        Expect: It uses LightningEnvironment and the fork start method.
        Why: Selecting the local environment must not silently replace the launcher mode.
        """
        strategy = _strategy({"devices": 2, "strategy": "ddp_fork"})
        self.assertIsInstance(strategy.cluster_environment, LightningEnvironment)
        self.assertEqual(strategy._start_method, "fork")

    def test_single_device_auto_avoids_slurm_worker_detection(self):
        """This test aims to verify that single-device auto mode avoids SLURM rank detection.

        Test ID: RU24
        Given: A single-device auto run with inherited SLURM task count and rank.
        When: Construct the worker environment.
        Expect: The worker omits SLURM_NTASKS and SLURM_PROCID while the coordinator retains them.
        Why: A local single-device job must not inherit a different SLURM rank.
        """
        with patch.dict(
            os.environ, {"SLURM_NTASKS": "52", "SLURM_PROCID": "7"}, clear=True
        ):
            env = _worker_environment(single_device=True)
            self.assertNotIn("SLURM_NTASKS", env)
            self.assertNotIn("SLURM_PROCID", env)
            self.assertEqual(os.environ["SLURM_NTASKS"], "52")
            self.assertEqual(os.environ["SLURM_PROCID"], "7")

    def test_distributed_worker_keeps_network_and_cuda_settings(self):
        """This test aims to verify that distributed workers inherit network and GPU settings.

        Test ID: RU25
        Given: Explicit CUDA visibility and NCCL, Gloo and thread settings.
        When: Construct the distributed worker environment.
        Expect: Those settings reach the worker unchanged.
        Why: Cluster-specific network and device choices must remain effective.
        """
        variables = {
            "CUDA_VISIBLE_DEVICES": "2,3",
            "NCCL_SOCKET_IFNAME": "ib0",
            "GLOO_SOCKET_IFNAME": "eth0",
            "OMP_NUM_THREADS": "4",
        }
        with patch.dict(os.environ, variables, clear=True):
            env = _worker_environment(single_device=False)
        self.assertEqual(env, variables)

    def test_unavailable_gpu_fails_before_preparation(self):
        """This test aims to verify that missing CUDA is reported before data generation.

        Test ID: RU26
        Given: A run requesting a GPU on a machine without CUDA.
        When: Start the experiment coordinator.
        Expect: A ValueError reports unavailable CUDA and no data is generated.
        Why: A hardware error should not waste time generating an unusable dataset.
        """
        self.config["execution"]["accelerator"] = "gpu"
        self.write()
        with patch(
            "operatorbench.experiments.run_models.torch.cuda.is_available",
            return_value=False,
        ):
            with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
                run_experiment(self.path, 0)
        self.assertFalse((self.root / "diffusion").exists())

    def test_requested_gpu_count_must_be_visible(self):
        """This test aims to verify that requested GPUs do not exceed visible devices.

        Test ID: RU27
        Given: Eight requested GPUs with only two visible through CUDA.
        When: Check the execution settings.
        Expect: A ValueError reports both requested and visible counts.
        Why: A job must not begin preparation when its GPU allocation is too small.
        """
        execution = {"accelerator": "gpu", "devices": 8}
        with (
            patch(
                "operatorbench.experiments.runtime.torch.cuda.is_available",
                return_value=True,
            ),
            patch(
                "operatorbench.experiments.runtime.torch.cuda.device_count",
                return_value=2,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "8 GPUs.*2 are visible"):
                _check_devices(execution)

    def test_workers_use_a_fresh_local_rendezvous(self):
        """This test aims to verify that independent jobs do not inherit another rendezvous.

        Test ID: RU28
        Given: Stale master address, port, node rank and local world-size variables.
        When: Construct the distributed worker environment.
        Expect: Those rendezvous variables are omitted from the workers.
        Why: Each case launches a separate process group on its allocated node.
        """
        values = {
            "MASTER_ADDR": "elsewhere",
            "MASTER_PORT": "12345",
            "NODE_RANK": "3",
            "GROUP_RANK": "3",
            "LOCAL_WORLD_SIZE": "8",
        }
        with patch.dict(os.environ, values, clear=True):
            env = _worker_environment(single_device=False)
        self.assertEqual(env, {})

    def test_nonzero_slurm_task_can_coordinate_a_distinct_case(self):
        """This test aims to verify that a nonzero SLURM task can coordinate its own case.

        Test ID: RU29
        Given: SLURM task and array index seven with no external distributed rank.
        When: Check the coordinator environment.
        Expect: The coordinator is accepted.
        Why: Array jobs must independently launch their assigned case on any task index.
        """
        values = {"SLURM_PROCID": "7", "SLURM_ARRAY_TASK_ID": "7"}
        with patch.dict(os.environ, values, clear=True):
            self.assertIsNone(_check_coordinator_environment())

    def test_nonzero_slurm_task_can_run_on_one_device(self):
        """This test aims to verify that a nonzero SLURM task can save a single-device run.

        Test ID: RU30
        Given: One CPU device and inherited SLURM task count 52 and task rank seven.
        When: Train and test a small FNO case.
        Expect: The run saves its final checkpoint and test result.
        Why: SLURM task rank must not suppress the local rank-zero output.
        """
        self.write_campaign()
        values = {
            "SLURM_NTASKS": "52",
            "SLURM_PROCID": "7",
            "SLURM_JOB_NAME": "test-allocation",
        }
        process = subprocess.run(
            [sys.executable, "-m", "operatorbench.runner", str(self.path), "0"],
            env={**os.environ, **values},
            capture_output=True,
            text=True,
        )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        directory = self.root / "diffusion" / "runs" / "small-run-fno-fold-0"
        self.assertTrue((directory / "checkpoints" / "last.ckpt").is_file())
        self.assertIn(
            "test/relative_l2_full",
            json.loads((directory / "result.json").read_text())["test"],
        )


if __name__ == "__main__":
    unittest.main()
