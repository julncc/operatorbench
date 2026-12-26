"""Check the runner's progress messages without starting training."""

from operatorbench.experiments import (
    execution,
    inspection,
    run_data,
    run_models,
    runtime,
    workers,
)

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch


class RunnerProgressTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.settings = {
            "run": {"case": "diffusion", "seed": 17, "fold": 2},
            "data": {
                "workers": 4,
                "cases": [{"name": "diffusion", "path": str(self.root / "data")}],
            },
            "model": {"model": "lsno"},
            "pretraining": {"enabled": False},
            "training": {"loss": "mse", "normalization": "none"},
        }

    def fit_log(self, *, resume):
        output = StringIO()
        with (
            patch.object(workers, "_joint_model", return_value=object()),
            patch.object(workers, "_trainer", return_value=MagicMock()),
            patch.object(workers, "_joint_module"),
            patch.object(workers, "_data_module"),
            redirect_stdout(output),
        ):
            workers._fit_worker(self.settings, object(), object(), self.root, resume)
        return output.getvalue()

    def pretraining_log(self, *, resume):
        self.settings["execution"] = {"accelerator": "cpu", "devices": 1}
        self.settings["training"]["epochs"] = 1
        self.settings["pretraining"]["epochs"] = 1
        output = StringIO()
        with (
            patch.object(workers, "make_pretrainer", return_value=MagicMock()),
            patch.object(workers, "_strategy", return_value="auto"),
            patch.object(workers, "_logger"),
            patch.object(workers, "_pretraining_module"),
            patch.object(workers, "_data_module"),
            redirect_stdout(output),
        ):
            workers._pretrain_worker(
                self.settings, object(), object(), self.root, resume
            )
        return output.getvalue()

    def worker_log(self, stage, scale):
        output = StringIO()
        worker = {
            "pretrain": "_pretrain_worker",
            "fit": "_fit_worker",
            "test": "_test_worker",
        }[stage]
        with (
            patch.dict("os.environ", {"LOCAL_RANK": "0"}),
            patch.object(workers, "load_experiment", return_value=self.settings),
            patch.object(workers, "_check_run_directory"),
            patch.object(workers, "_output_roots", return_value=(self.root, ())),
            patch.object(workers, "verify_run"),
            patch.object(workers, "_load_case"),
            patch.object(workers, "_normalization_scale", return_value=scale),
            patch.object(workers.pl, "seed_everything"),
            patch.object(workers, "_model"),
            patch.object(workers, worker),
            redirect_stdout(output),
        ):
            workers._worker(stage, self.root, output=self.root / "test.json")
        return output.getvalue()

    def test_workers_report_normalization_scales(self):
        """This test aims to verify that workers report the scales used for their inputs.

        Test ID: RPR16
        Given: Pretraining, joint training and testing with two channel scales.
        When: Start each worker with its training operation replaced by a stub.
        Expect: Each stage names its inputs and shows both scales with run context.
        Why: Users need to see when and how fields are normalized.
        """
        labels = {
            "pretrain": "pretraining histories and targets",
            "fit": "training and validation histories and targets",
            "test": "test histories and targets",
        }
        for stage, label in labels.items():
            with self.subTest(stage=stage):
                output = self.worker_log(stage, torch.tensor([2.0, 4.0]))
                self.assertIn("[problem=diffusion fold=2 model=lsno]", output)
                self.assertIn(
                    f"Normalizing {label} using per-channel scales [2.0, 4.0]", output
                )

    def test_evaluation_workers_report_prediction_denormalization(self):
        """This test aims to verify that evaluation workers report prediction restoration.

        Test ID: RPR17
        Given: Joint training and testing with two channel scales.
        When: Start each worker with its training operation replaced by a stub.
        Expect: Each reports restoring its predictions for physical-unit relative L2.
        Why: Users need to know which metrics use physical units and the scale used.
        """
        for stage, role in (("fit", "validation"), ("test", "test")):
            with self.subTest(stage=stage):
                output = self.worker_log(stage, torch.tensor([2.0, 4.0]))
                self.assertIn(
                    f"Denormalizing {role} predictions for physical-unit relative L2 "
                    "using per-channel scales [2.0, 4.0]",
                    output,
                )

    def test_disabled_normalization_does_not_report_scaling(self):
        """This test aims to verify that unscaled workers do not claim to scale fields.

        Test ID: RPR18
        Given: Pretraining, joint training and testing with no normalization scale.
        When: Start each worker with its training operation replaced by a stub.
        Expect: No normalization or denormalization message is printed.
        Why: Progress messages must reflect the configured operations.
        """
        for stage in ("pretrain", "fit", "test"):
            with self.subTest(stage=stage):
                output = self.worker_log(stage, None)
                self.assertNotIn("Normalizing", output)
                self.assertNotIn("Denormalizing", output)

    def test_fresh_training_reports_starting_from_scratch(self):
        """This test aims to verify that fresh training reports a scratch start.

        Test ID: RPR09
        Given: A fresh run without transport pretraining.
        When: Start joint training.
        Expect: The message says no joint checkpoint will be loaded and training starts from scratch.
        Why: A new run's initialization should be clear even if unrelated checkpoints exist.
        """
        output = self.fit_log(resume=False)
        self.assertIn(
            "no joint-training checkpoint will be loaded; starting from scratch", output
        )

    def test_resume_without_joint_checkpoint_reports_starting_from_scratch(self):
        """This test aims to verify that a resume without a checkpoint reports a scratch start.

        Test ID: RPR10
        Given: A resumed run without a joint checkpoint or transport pretraining.
        When: Start joint training.
        Expect: The message says the run has no joint checkpoint and starts from scratch.
        Why: Users must know whether an interrupted run actually restored model weights.
        """
        output = self.fit_log(resume=True)
        self.assertIn(
            "No joint-training checkpoint in this run; starting from scratch", output
        )

    def test_fresh_joint_training_reports_pretrained_initialization(self):
        """This test aims to verify that fresh joint training reports pretrained initialization.

        Test ID: RPR11
        Given: A fresh joint run with transport pretraining enabled.
        When: Start joint training using the pretrained model.
        Expect: The message says no joint checkpoint is loaded and identifies pretrained weights.
        Why: Pretrained initialization must not be described as starting from scratch.
        """
        self.settings["pretraining"]["enabled"] = True
        output = self.fit_log(resume=False)
        self.assertIn(
            "no joint-training checkpoint will be loaded; starting with pretrained transport weights",
            output,
        )

    def test_fresh_pretraining_reports_starting_from_scratch(self):
        """This test aims to verify that fresh transport pretraining reports a scratch start.

        Test ID: RPR12
        Given: A fresh transport pretraining run.
        When: Start pretraining.
        Expect: The message says no checkpoint is loaded and pretraining starts from scratch.
        Why: The user should know that pretraining starts with new weights.
        """
        output = self.pretraining_log(resume=False)
        self.assertIn(
            "Fresh pretraining: no checkpoint will be loaded; starting from scratch",
            output,
        )

    def test_resume_without_joint_checkpoint_reports_pretrained_initialization(self):
        """This test aims to verify that a resume without a joint checkpoint reports pretrained weights.

        Test ID: RPR15
        Given: A resumed run with pretraining enabled and no joint checkpoint.
        When: Start joint training.
        Expect: The message says no joint checkpoint exists and pretrained weights are used.
        Why: Restarting joint training can still use the completed transport pretraining.
        """
        self.settings["pretraining"]["enabled"] = True
        output = self.fit_log(resume=True)
        self.assertIn(
            "No joint-training checkpoint in this run; starting with pretrained transport weights",
            output,
        )

    def test_resume_without_pretraining_checkpoint_reports_starting_from_scratch(self):
        """This test aims to verify that missing pretraining checkpoints are reported.

        Test ID: RPR13
        Given: A resumed run with no pretraining checkpoint in its own directory.
        When: Start transport pretraining.
        Expect: The message says there is no local checkpoint and pretraining starts from scratch.
        Why: A resumed experiment may still need to begin pretraining again.
        """
        output = self.pretraining_log(resume=True)
        self.assertIn(
            "No pretraining checkpoint in this run; starting pretraining from scratch",
            output,
        )

    def test_joint_resume_reports_checkpoint_overrides_pretraining(self):
        """This test aims to verify that joint resume explains which weights take precedence.

        Test ID: RPR14
        Given: A local joint checkpoint and enabled transport pretraining.
        When: Resume joint training.
        Expect: The message says the joint checkpoint replaces the pretrained initialization.
        Why: Loading pretraining first must not imply its weights remain after checkpoint restore.
        """
        self.settings["pretraining"]["enabled"] = True
        checkpoint = self.root / "checkpoints" / "last.ckpt"
        checkpoint.parent.mkdir()
        checkpoint.touch()
        output = self.fit_log(resume=True)
        self.assertIn(
            "joint checkpoint restores the model and replaces its pretrained initialization",
            output,
        )

    def test_missing_preparation_reports_generation(self):
        """This test aims to verify that missing data is reported as generation.

        Test ID: RPR01
        Given: The diffusion preparation path does not exist and four workers are configured.
        When: Load the case with the data adapter replaced by a stub.
        Expect: The message names the problem, fold, destination and worker count.
        Why: Users need to recognize the potentially long data generation stage.
        """
        output = StringIO()
        spec = SimpleNamespace(
            name="diffusion",
            artifact_path=self.root / "data",
            source=SimpleNamespace(kind="generated"),
        )
        with (
            patch.object(run_data, "selected_case", return_value=spec),
            patch.object(run_data, "load_source_case"),
            redirect_stdout(output),
        ):
            run_data._load_case(self.settings)
        self.assertIn("[problem=diffusion fold=2] Generating data", output.getvalue())
        self.assertIn(f"{self.root / 'data'} with 4 workers", output.getvalue())

    def test_existing_preparation_reports_loading(self):
        """This test aims to verify that existing data is reported as loading.

        Test ID: RPR02
        Given: The configured diffusion preparation directory exists.
        When: Load the case with the data adapter replaced by a stub.
        Expect: The message names the saved data path and says it is being loaded.
        Why: Reusing a preparation must be distinguishable from generating it.
        """
        (self.root / "data").mkdir()
        output = StringIO()
        spec = SimpleNamespace(
            name="diffusion",
            artifact_path=self.root / "data",
            source=SimpleNamespace(kind="generated"),
        )
        with (
            patch.object(run_data, "selected_case", return_value=spec),
            patch.object(run_data, "load_source_case"),
            redirect_stdout(output),
        ):
            run_data._load_case(self.settings)
        self.assertIn(
            f"Loading saved data from {self.root / 'data'}", output.getvalue()
        )

    def test_nonzero_distributed_rank_does_not_repeat_message(self):
        """This test aims to verify that nonzero ranks do not print progress messages.

        Test ID: RPR03
        Given: A worker with LOCAL_RANK equal to three.
        When: Report a training stage.
        Expect: The worker writes no progress message.
        Why: Eight workers should not print eight copies of the same event.
        """
        output = StringIO()
        with patch.dict("os.environ", {"LOCAL_RANK": "3"}), redirect_stdout(output):
            runtime._progress(self.settings, "Starting joint training")
        self.assertEqual(output.getvalue(), "")

    def test_resume_reports_selected_training_checkpoint(self):
        """This test aims to verify that training reports its local resume checkpoint.

        Test ID: RPR04
        Given: A local last.ckpt in the selected LSNO run.
        When: Resume joint training with a stub trainer.
        Expect: The message includes the problem, fold, model and checkpoint path.
        Why: Users need to identify the weights being restored for this run.
        """
        checkpoint = self.root / "checkpoints" / "last.ckpt"
        checkpoint.parent.mkdir()
        checkpoint.touch()
        output = StringIO()
        with (
            patch.object(workers, "_joint_model", return_value=object()),
            patch.object(workers, "_trainer", return_value=MagicMock()),
            patch.object(workers, "_joint_module"),
            patch.object(workers, "_data_module"),
            redirect_stdout(output),
        ):
            workers._fit_worker(self.settings, object(), object(), self.root, True)
        self.assertIn("[problem=diffusion fold=2 model=lsno]", output.getvalue())
        self.assertIn(
            f"Resuming training from checkpoint: {checkpoint}", output.getvalue()
        )

    def test_loss_plot_reports_output_path(self):
        """This test aims to verify that loss plotting reports its destination.

        Test ID: RPR05
        Given: An LSNO run with metrics supplied by a stub.
        When: Generate the loss plot with rendering replaced by stubs.
        Expect: The message identifies the problem, fold, model and PNG path.
        Why: Users need to know when and where the training curves are saved.
        """
        output = StringIO()
        with (
            patch.object(inspection.run_plots, "save_loss_plot"),
            redirect_stdout(output),
        ):
            inspection._loss_plot(self.settings, self.root)
        self.assertIn("[problem=diffusion fold=2 model=lsno]", output.getvalue())
        self.assertIn(str(self.root / "plots" / "loss.png"), output.getvalue())

    def test_pretrained_weights_report_their_checkpoint(self):
        """This test aims to verify that loading pretraining reports its checkpoint.

        Test ID: RPR07
        Given: LSNO joint training with a saved transport pretraining checkpoint.
        When: Load the pretrained model through a stub checkpoint reader.
        Expect: The message identifies the problem, fold, model and checkpoint path.
        Why: It must be clear which pretrained weights initialize joint training.
        """
        self.settings["pretraining"]["enabled"] = True
        checkpoint = self.root / "pretraining" / "checkpoints" / "last.ckpt"
        output = StringIO()
        with (
            patch.object(run_models, "_pretraining_module", return_value=MagicMock()),
            patch.object(run_models, "_local_checkpoint", return_value=checkpoint),
            patch.object(run_models.torch, "load", return_value={"state_dict": {}}),
            redirect_stdout(output),
        ):
            run_models._joint_model(self.settings, object(), self.root)
        self.assertIn("[problem=diffusion fold=2 model=lsno]", output.getvalue())
        self.assertIn(
            f"Loading transport pretraining checkpoint: {checkpoint}", output.getvalue()
        )

    def test_plotting_reports_the_loaded_model_checkpoint(self):
        """This test aims to verify that plotting reports its model checkpoint.

        Test ID: RPR08
        Given: A selected LSNO checkpoint and a stub model.
        When: Restore the model for plotting.
        Expect: The message identifies the problem, fold, model and checkpoint path.
        Why: A plotted prediction must be traceable to the model weights it used.
        """
        checkpoint = self.root / "checkpoints" / "best-epoch=001.ckpt"
        (self.root / "data.json").write_text("{}")
        output = StringIO()
        with (
            patch.object(run_models, "_model"),
            patch.object(run_models, "_joint_module", return_value=MagicMock()),
            patch.object(run_models, "_local_checkpoint", return_value=checkpoint),
            patch.object(run_models.torch, "load", return_value={"state_dict": {}}),
            redirect_stdout(output),
        ):
            run_models._prediction_model(
                self.settings,
                SimpleNamespace(snapshot={}),
                self.root,
                device="cpu",
                checkpoint_path=checkpoint,
            )
        self.assertIn("[problem=diffusion fold=2 model=lsno]", output.getvalue())
        self.assertIn(
            f"Loading model checkpoint for plots: {checkpoint}", output.getvalue()
        )

    def test_training_and_test_stages_are_announced(self):
        """This test aims to verify that joint training and testing are announced.

        Test ID: RPR06
        Given: A fresh LSNO run with transport pretraining disabled.
        When: Execute it with stage launches and plots replaced by stubs.
        Expect: Messages announce training and testing in order and name the test checkpoint.
        Why: The user must be able to distinguish training from later evaluation.
        """
        checkpoint = self.root / "checkpoints" / "best-epoch=001.ckpt"

        def launch(directory, stage, *, resume=False, output=None):
            if stage == "test":
                output.write_text(json.dumps({"metrics": {}}))

        output = StringIO()
        with (
            patch.object(execution, "_launch", side_effect=launch),
            patch.object(execution, "_loss_plot"),
            patch.object(execution, "_checkpoint", return_value=checkpoint),
            redirect_stdout(output),
        ):
            execution._execute(self.settings, self.root, resume=False)
        text = output.getvalue()
        self.assertLess(
            text.index("Starting joint training"),
            text.index("Starting test evaluation"),
        )
        self.assertIn(str(checkpoint), text)
        self.assertIn("[problem=diffusion fold=2 model=lsno]", text)
