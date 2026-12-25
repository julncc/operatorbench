"""Check Lightning rollout training, logging and distributed sampling."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import socket
import tempfile
import unittest

import lightning.pytorch as pl
import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_

from operatorbench.data.containers import CaseData, RoleData
from operatorbench.data.batches import make_loaders
from operatorbench.training.losses import rollout_loss
from operatorbench.training.rollout import rollout
from operatorbench.models import FNO2d, LSNO, SNO
from operatorbench.training.rollout_training import (
    RolloutTraining,
    TrajectoryData,
    _check_gradients,
    make_trainer,
)


def make_case():
    """Create distinct scalar trajectories with two contexts and two targets."""

    def role(start, count):
        index = torch.arange(start, start + count, dtype=torch.float32)
        frame = torch.arange(4, dtype=torch.float32)
        values = 1.0 + index[:, None] * 0.1 + frame[None, :] * 0.2
        values = values.reshape(count, 4, 1, 1, 1)
        ids = tuple(str(i) for i in range(start, start + count))
        return RoleData(values, ids, ids, ("same-source",) * count)

    return CaseData(
        "case", Path("."), 0, role(0, 4), role(4, 2), role(6, 2), np.arange(4), 2
    )


class ScaleModel(nn.Module):
    """Predict a scalar multiple of the most recent frame."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.8))

    def forward(self, inputs):
        return inputs[:, -1:] * self.weight


class TransportModel(ScaleModel):
    """Expose a nonzero weighted velocity penalty and alignment output."""

    def __init__(self):
        super().__init__()
        self.w_align = 0.2

    def forward(self, inputs):
        aligned = inputs[:, -1:]
        return aligned * self.weight, {
            "z_last": aligned,
            "reg": self.weight.square() * 0.03,
        }


class RecordEpochs(pl.Callback):
    """Save each epoch's rank indices and final synchronized weight."""

    def __init__(self, path):
        super().__init__()
        self.path = str(path)
        self.epochs = []

    def on_train_epoch_start(self, trainer, module):
        sampler = trainer.datamodule.loaders.train.sampler
        local = torch.tensor(list(sampler), device=module.device)
        self.epochs.append(module.all_gather(local).cpu().tolist())

    def on_train_end(self, trainer, module):
        weights = module.all_gather(module.model.weight.detach()).cpu().tolist()
        if trainer.is_global_zero:
            metrics = {
                name: value.item() for name, value in trainer.callback_metrics.items()
            }
            Path(self.path).write_text(
                json.dumps(
                    {"epochs": self.epochs, "weights": weights, "metrics": metrics}
                )
            )


class CheckSynchronizedParameters(pl.Callback):
    """Compare real and complex model parameters across workers."""

    def on_train_end(self, trainer, module):
        for name, parameter in module.model.named_parameters():
            value = parameter.detach()
            if value.is_complex():
                value = torch.view_as_real(value)
            gathered = module.all_gather(value.contiguous())
            torch.testing.assert_close(gathered[0], gathered[1], msg=name)


class RecordTrainingLoss(pl.Callback):
    """Record the objective Lightning will differentiate."""

    def __init__(self):
        super().__init__()
        self.value = None

    def on_before_backward(self, trainer, module, loss):
        self.value = loss.detach().cpu().clone()


def spatial_case():
    """Give each saved role an 8-by-8 spatially varying field."""
    case = make_case()
    pattern = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8, 1) / 100

    def spatial(role):
        return replace(role, trajectories=(role.trajectories + pattern).contiguous())

    return replace(
        case, train=spatial(case.train), val=spatial(case.val), test=spatial(case.test)
    )


def trainer(**kwargs):
    options = dict(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        use_distributed_sampler=False,
        gradient_clip_val=10.0,
    )
    options.update(kwargs)
    return pl.Trainer(**options)


class TrainingTests(unittest.TestCase):
    def test_nonfinite_gradient_identifies_parameter(self):
        """This test aims to verify that the gradient check identifies a nonfinite parameter gradient.

        Test ID: TR19
        Given: A model whose weight gradient contains NaN.
        When: Check its gradients before an optimizer update.
        Expect: The error names the weight and the number of nonfinite values.
        Why: A bad backward pass should be traced before it corrupts model weights.
        """
        model = ScaleModel()
        model.weight.grad = torch.tensor(float("nan"))
        with self.assertRaisesRegex(ValueError, r"weight \(1 nonfinite values\)"):
            _check_gradients(model)

    def test_gradient_norm_overflow_is_rejected(self):
        """This test aims to verify that the gradient check rejects an overflowing norm.

        Test ID: TR20
        Given: A weight gradient with finite values whose float32 norm overflows.
        When: Check its gradients before an optimizer update.
        Expect: The error names the weight and reports zero nonfinite values.
        Why: An infinite clipping norm can corrupt weights even when entries are finite.
        """
        model = nn.Linear(2, 1, bias=False)
        model.weight.grad = torch.full_like(model.weight, 2e19)
        with self.assertRaisesRegex(ValueError, r"weight \(0 nonfinite values\)"):
            _check_gradients(model)

    def test_finite_gradients_are_unchanged_by_check(self):
        """This test aims to verify that checking finite gradients does not modify them.

        Test ID: TR21
        Given: A model with a finite weight gradient.
        When: Check its gradients before an optimizer update.
        Expect: The gradient retains its original value.
        Why: Diagnostic validation must not change a valid training update.
        """
        model = ScaleModel()
        model.weight.grad = torch.tensor(4.0)
        _check_gradients(model)
        torch.testing.assert_close(model.weight.grad, torch.tensor(4.0))

    def test_training_stops_before_update_for_nonfinite_backward(self):
        """This test aims to verify that Lightning stops before applying a nonfinite gradient.

        Test ID: TR22
        Given: A model with finite forward predictions and a backward pass returning NaN.
        When: Train one joint rollout batch.
        Expect: Training reports the bad weight gradient and leaves its weight unchanged.
        Why: Finite predictions and loss do not guarantee a safe optimizer update.
        """

        class BadBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return value.clone()

            @staticmethod
            def backward(ctx, gradient):
                return torch.full_like(gradient, float("nan"))

        class BadGradientModel(ScaleModel):
            def forward(self, inputs):
                return BadBackward.apply(super().forward(inputs))

        model = BadGradientModel()
        initial = model.weight.detach().clone()
        module = RolloutTraining(model, loss="mse", checkpoint_steps=False)
        with self.assertRaisesRegex(ValueError, "gradient norm is nonfinite"):
            trainer(limit_train_batches=1, limit_val_batches=0).fit(
                module,
                datamodule=TrajectoryData(
                    make_case(), batch_size=2, workers=0, seed=17
                ),
            )
        torch.testing.assert_close(model.weight, initial)

    def test_two_rank_training_stops_for_one_rank_nonfinite_gradient(self):
        """This test aims to verify that distributed training stops on a nonfinite gradient.

        Test ID: TR23
        Given: Two training ranks and a backward pass that returns NaN on rank one.
        When: Train one batch with distributed gradient averaging.
        Expect: Training raises an error identifying the nonfinite gradient.
        Why: A bad gradient on one device must not silently corrupt all model replicas.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")

        class BadRankBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return value.clone()

            @staticmethod
            def backward(ctx, gradient):
                if torch.distributed.get_rank() == 1:
                    return torch.full_like(gradient, float("nan"))
                return gradient

        class BadRankModel(ScaleModel):
            def forward(self, inputs):
                return BadRankBackward.apply(super().forward(inputs))

        module = RolloutTraining(BadRankModel(), loss="mse", checkpoint_steps=False)
        run = trainer(
            devices=2, strategy="ddp_fork", limit_train_batches=1, limit_val_batches=0
        )
        with self.assertRaisesRegex(Exception, "gradient norm is nonfinite"):
            run.fit(
                module,
                datamodule=TrajectoryData(
                    make_case(), batch_size=1, workers=0, seed=17
                ),
            )

    def test_training_logs_each_loss_component_per_step(self):
        """This test aims to verify that Lightning reports each training loss component.

        Test ID: TR18
        Given: A transport-style model and a single training batch.
        When: Train one batch and inspect its epoch metrics.
        Expect: Task, weighted alignment and weighted velocity means match direct calculations.
        Why: Logged components should expose the quantities making up the objective.
        """
        case = make_case()
        model = TransportModel()
        reference_model = deepcopy(model)
        context, targets = next(
            iter(make_loaders(case, batch_size=2, workers=0, seed=17).train)
        )
        result = rollout(reference_model, context, targets.shape[1])
        expected = rollout_loss(
            result, targets, "mse", alignment_weight=reference_model.w_align
        )
        run = trainer(limit_train_batches=1, limit_val_batches=0)
        run.fit(
            RolloutTraining(model, loss="mse", checkpoint_steps=False),
            datamodule=TrajectoryData(case, batch_size=2, workers=0, seed=17),
        )
        for name, values in (
            ("task", expected.task),
            ("alignment", expected.alignment),
            ("velocity", expected.velocity),
        ):
            with self.subTest(component=name):
                torch.testing.assert_close(
                    run.callback_metrics[f"train/{name}_per_step"],
                    values.mean().detach(),
                )

    def test_actual_operator_checkpoints_restore_predictions(self):
        """This test aims to verify that saved Lightning weights restore each operator model.

        Test ID: TR15
        Given: Small FNO, SNO and LSNO models after one training epoch.
        When: Restore each saved state into a fresh training module.
        Expect: Its rollout predictions match the trained model.
        Why: Checkpoints must support later evaluation of all model variants.
        """
        models = (
            FNO2d(
                in_channels=2,
                out_channels=1,
                hidden_channels=4,
                n_modes=(4, 4),
                n_layers=1,
            ),
            SNO(2, 1, 8, shears=(), hidden_channels=4, n_layers=1),
            LSNO(
                2,
                1,
                8,
                shears=(),
                core_width=2,
                core_layers=1,
                warp_flows=1,
                warp_width=2,
                warp_modes=2,
                warp_layers=1,
                warp_sigma=0.5,
                warp_steps=1,
            ),
        )
        for model in models:
            with (
                self.subTest(model=type(model).__name__),
                tempfile.TemporaryDirectory() as directory,
            ):
                fresh = deepcopy(model)
                module = RolloutTraining(model, loss="mse", checkpoint_steps=False)
                run = make_trainer(
                    output_dir=directory, accelerator="cpu", devices=1, max_epochs=1
                )
                case = spatial_case()
                run.fit(
                    module,
                    datamodule=TrajectoryData(case, batch_size=2, workers=0, seed=17),
                )
                saved = torch.load(
                    Path(directory) / "checkpoints" / "last.ckpt", weights_only=False
                )
                restored = RolloutTraining(fresh, loss="mse", checkpoint_steps=False)
                restored.load_state_dict(saved["state_dict"])
                context = case.test.trajectories[:, : case.history]
                actual = rollout(module.model, context, 2).predictions
                expected = rollout(restored.model, context, 2).predictions
                torch.testing.assert_close(actual, expected)

    def test_trainer_defaults_to_500_epochs(self):
        """This test aims to verify that make_trainer defaults to 500 epochs.

        Test ID: TR16
        Given: A CPU trainer created without overriding its epoch count.
        When: Inspect its epoch budget.
        Expect: The epoch budget is 500.
        Why: The requested training duration must reach Lightning.
        """
        with tempfile.TemporaryDirectory() as directory:
            run = make_trainer(output_dir=directory, accelerator="cpu", devices=1)
            self.assertEqual(run.max_epochs, 500)

    def test_trainer_defaults_to_norm_clipping(self):
        """This test aims to verify that make_trainer clips gradient norm at 10.

        Test ID: TR17
        Given: A CPU trainer created without overriding its clipping threshold.
        When: Inspect its gradient clipping settings.
        Expect: The threshold is 10 and the algorithm is norm clipping.
        Why: The reference training recipe clips the global gradient norm.
        """
        with tempfile.TemporaryDirectory() as directory:
            run = make_trainer(output_dir=directory, accelerator="cpu", devices=1)
            self.assertEqual(run.gradient_clip_val, 10.0)
            self.assertEqual(run.gradient_clip_algorithm, "norm")

    def test_two_rank_updates_match_single_rank_for_same_global_batch(self):
        """This test aims to verify that two-rank updates match one-rank updates.

        Test ID: TR13
        Given: The same model, data, seed and global batch size of two.
        When: Train for two epochs with one CPU rank and then two CPU ranks.
        Expect: The final model weights agree within float32 tolerance.
        Why: Distributed gradient averaging must preserve the global-batch objective.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        single = RolloutTraining(ScaleModel(), loss="mse", checkpoint_steps=True)
        trainer(max_epochs=2).fit(
            single,
            datamodule=TrajectoryData(make_case(), batch_size=2, workers=0, seed=17),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranks.json"
            distributed = RolloutTraining(
                ScaleModel(), loss="mse", checkpoint_steps=True
            )
            run = trainer(
                devices=2,
                strategy="ddp_fork",
                max_epochs=2,
                callbacks=[RecordEpochs(path)],
            )
            run.fit(
                distributed,
                datamodule=TrajectoryData(
                    make_case(), batch_size=1, workers=0, seed=17
                ),
            )
            recorded = json.loads(path.read_text())
        self.assertAlmostEqual(
            recorded["weights"][0], single.model.weight.item(), places=6
        )

    def test_two_rank_validation_matches_single_rank(self):
        """This test aims to verify that distributed validation reduces over all held-out samples.

        Test ID: TR14
        Given: Identical models and the same validation trajectories split across one or two ranks.
        When: Perform validation without training.
        Expect: The reported full relative L2 metrics agree.
        Why: Distributed metric reduction must not bias the validation result.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        single = RolloutTraining(ScaleModel(), loss="mse", checkpoint_steps=False)
        expected = trainer().validate(
            single,
            datamodule=TrajectoryData(make_case(), batch_size=2, workers=0, seed=17),
            verbose=False,
        )[0]["val/relative_l2_full"]
        distributed = RolloutTraining(ScaleModel(), loss="mse", checkpoint_steps=False)
        actual = trainer(devices=2, strategy="ddp_fork").validate(
            distributed,
            datamodule=TrajectoryData(make_case(), batch_size=1, workers=0, seed=17),
            verbose=False,
        )[0]["val/relative_l2_full"]
        self.assertAlmostEqual(actual, expected, places=6)

    def test_metrics_files_are_preserved_on_resume(self):
        """This test aims to verify that resuming training preserves earlier CSV metrics.

        Test ID: TR11
        Given: A completed one-epoch run and its checkpoint in an experiment folder.
        When: Resume training for a second epoch in the same folder.
        Expect: Separate CSV metric files exist for the original and resumed sessions.
        Why: Resuming must not silently erase the earlier loss history.
        """
        with tempfile.TemporaryDirectory() as directory:

            def module():
                return RolloutTraining(ScaleModel(), loss="mse", checkpoint_steps=False)

            def data():
                return TrajectoryData(make_case(), batch_size=2, workers=0, seed=17)

            first = make_trainer(
                output_dir=directory, accelerator="cpu", devices=1, max_epochs=1
            )
            first.fit(module(), datamodule=data())
            original = next((Path(directory) / "logs").glob("version_*/metrics.csv"))
            contents = original.read_text()
            resumed = make_trainer(
                output_dir=directory, accelerator="cpu", devices=1, max_epochs=2
            )
            resumed.fit(
                module(),
                datamodule=data(),
                ckpt_path=Path(directory) / "checkpoints" / "last.ckpt",
            )
            self.assertEqual(original.read_text(), contents)
            self.assertEqual(
                len(list((Path(directory) / "logs").glob("version_*/metrics.csv"))), 2
            )

    def test_two_rank_training_accepts_all_operator_models(self):
        """This test aims to verify that two Lightning ranks can train each operator model.

        Test ID: TR12
        Given: Small FNO, SNO and LSNO models and disjoint trajectory shards.
        When: Train each model for one epoch on two CPU workers.
        Expect: Every corresponding real or complex model parameter is synchronized.
        Why: Distributed training must work for the actual spectral layers, not only scalar models.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        models = (
            FNO2d(
                in_channels=2,
                out_channels=1,
                hidden_channels=4,
                n_modes=(4, 4),
                n_layers=1,
            ),
            SNO(2, 1, 8, shears=(), hidden_channels=4, n_layers=1),
            LSNO(
                2,
                1,
                8,
                shears=(),
                core_width=2,
                core_layers=1,
                warp_flows=1,
                warp_width=2,
                warp_modes=2,
                warp_layers=1,
                warp_sigma=0.5,
                warp_steps=1,
            ),
        )
        for model in models:
            with self.subTest(model=type(model).__name__):
                run = trainer(
                    accelerator="cpu",
                    devices=2,
                    strategy="ddp_fork",
                    max_epochs=1,
                    callbacks=[CheckSynchronizedParameters()],
                )
                run.fit(
                    RolloutTraining(model, loss="mse", checkpoint_steps=True),
                    datamodule=TrajectoryData(
                        spatial_case(), batch_size=1, workers=0, seed=17
                    ),
                )

    def test_training_update_matches_direct_rollout(self):
        """This test aims to verify that Lightning training performs the expected rollout update.

        Test ID: TR01
        Given: Identical scalar models, one shuffled batch and the same Adam settings.
        When: Perform one Lightning update and one direct rollout-loss update.
        Expect: The resulting weights agree.
        Why: Wiring the rollout into Lightning must preserve the training objective.
        """
        case = make_case()
        actual = ScaleModel()
        expected = deepcopy(actual)
        data = TrajectoryData(case, batch_size=2, workers=0, seed=17)
        batch = next(iter(make_loaders(case, batch_size=2, workers=0, seed=17).train))
        context, targets = batch
        optimizer = torch.optim.Adam(
            expected.parameters(), lr=0.001, weight_decay=0.0001
        )
        result = rollout(expected, context, targets.shape[1], checkpoint_steps=False)
        rollout_loss(result, targets, "relative_l2").total.backward()
        clip_grad_norm_(expected.parameters(), 10.0)
        optimizer.step()
        module = RolloutTraining(actual, loss="relative_l2", checkpoint_steps=False)
        trainer(limit_train_batches=1, limit_val_batches=0).fit(module, datamodule=data)
        torch.testing.assert_close(actual.weight, expected.weight)

    def test_lightning_objective_includes_alignment_and_velocity(self):
        """This test aims to verify that Lightning includes alignment and velocity in its objective.

        Test ID: TR02
        Given: Identical transport-style models with nonzero alignment and velocity weights.
        When: Compare Lightning's objective with the direct joint-loss calculation.
        Expect: Both loss values agree.
        Why: Lagrangian joint training must include its configured transport penalties.
        """
        case = make_case()
        actual = TransportModel()
        expected = deepcopy(actual)
        context, targets = next(
            iter(make_loaders(case, batch_size=2, workers=0, seed=17).train)
        )
        result = rollout(expected, context, targets.shape[1], checkpoint_steps=False)
        expected_loss = rollout_loss(
            result, targets, "mse", alignment_weight=expected.w_align
        ).total
        module = RolloutTraining(actual, loss="mse", checkpoint_steps=False)
        recorder = RecordTrainingLoss()
        trainer(limit_train_batches=1, limit_val_batches=0, callbacks=[recorder]).fit(
            module, datamodule=TrajectoryData(case, batch_size=2, workers=0, seed=17)
        )
        torch.testing.assert_close(recorder.value, expected_loss.detach())

    def test_step_lr_updates_after_each_epoch(self):
        """This test aims to verify that Lightning applies StepLR after training epochs.

        Test ID: TR03
        Given: A scheduler that halves the learning rate every epoch.
        When: Train for two epochs starting at 0.001.
        Expect: The optimizer learning rate is 0.00025.
        Why: The full training schedule steps once per epoch rather than per batch.
        """
        module = RolloutTraining(
            ScaleModel(),
            loss="mse",
            scheduler_step=1,
            scheduler_gamma=0.5,
            checkpoint_steps=False,
        )
        run = trainer(max_epochs=2, limit_val_batches=0)
        run.fit(
            module,
            datamodule=TrajectoryData(make_case(), batch_size=2, workers=0, seed=17),
        )
        self.assertAlmostEqual(run.optimizers[0].param_groups[0]["lr"], 0.00025)

    def test_validation_relative_error_uses_saved_validation_trajectories(self):
        """This test aims to verify that Lightning validation evaluates the validation role.

        Test ID: TR04
        Given: Validation trajectories distinct from the training trajectories.
        When: Run one validation pass and compute the same rollout metric directly.
        Expect: The reported full relative L2 agrees with the direct validation result.
        Why: Validation metrics must not use the training or test trajectories.
        """
        from operatorbench.training.metrics import relative_l2_full

        case = make_case()
        module = RolloutTraining(ScaleModel(), loss="mse", checkpoint_steps=False)
        data = TrajectoryData(case, batch_size=2, workers=0, seed=17)
        output = trainer().validate(module, datamodule=data, verbose=False)[0]
        context = case.val.trajectories[:, : case.history]
        targets = case.val.trajectories[:, case.history :]
        expected = relative_l2_full(
            rollout(module.model, context, 2).predictions, targets
        )
        self.assertAlmostEqual(
            output["val/relative_l2_full"], expected.item(), places=6
        )

    def test_test_relative_error_uses_saved_test_trajectories(self):
        """This test aims to verify that Lightning test evaluates the test role.

        Test ID: TR05
        Given: Test trajectories distinct from the validation trajectories.
        When: Run one test pass and compute the same rollout metric directly.
        Expect: The reported full relative L2 agrees with the direct test result.
        Why: Final evaluation must use only held-out test data.
        """
        from operatorbench.training.metrics import relative_l2_full

        case = make_case()
        module = RolloutTraining(ScaleModel(), loss="mse", checkpoint_steps=False)
        data = TrajectoryData(case, batch_size=2, workers=0, seed=17)
        output = trainer().test(module, datamodule=data, verbose=False)[0]
        context = case.test.trajectories[:, : case.history]
        targets = case.test.trajectories[:, case.history :]
        expected = relative_l2_full(
            rollout(module.model, context, 2).predictions, targets
        )
        self.assertAlmostEqual(
            output["test/relative_l2_full"], expected.item(), places=6
        )

    def test_latest_checkpoint_and_csv_are_saved(self):
        """This test aims to verify that make_trainer saves the latest checkpoint and metrics.

        Test ID: TR06
        Given: A one-epoch CPU training run in a temporary experiment directory.
        When: Fit the model with make_trainer.
        Expect: A last checkpoint and CSV metrics file exist inside the directory.
        Why: Training state and losses must be available after the process ends.
        """
        with tempfile.TemporaryDirectory() as directory:
            run = make_trainer(
                output_dir=directory, accelerator="cpu", devices=1, max_epochs=1
            )
            run.fit(
                RolloutTraining(ScaleModel(), loss="mse", checkpoint_steps=False),
                datamodule=TrajectoryData(
                    make_case(), batch_size=2, workers=0, seed=17
                ),
            )
            self.assertTrue((Path(directory) / "checkpoints" / "last.ckpt").is_file())
            self.assertEqual(
                len(list((Path(directory) / "logs").glob("version_*/metrics.csv"))), 1
            )

    def test_checkpoint_resumes_optimizer_and_scheduler(self):
        """This test aims to verify that the latest checkpoint resumes optimizer and scheduler state.

        Test ID: TR07
        Given: A one-epoch checkpoint and an identical two-epoch uninterrupted run.
        When: Resume the checkpoint for its second epoch.
        Expect: Final weights and learning rates match the uninterrupted run.
        Why: Resuming must not restart the optimizer or change the learning-rate schedule.
        """

        def module():
            return RolloutTraining(
                ScaleModel(),
                loss="mse",
                scheduler_step=1,
                scheduler_gamma=0.5,
                checkpoint_steps=False,
            )

        def data():
            return TrajectoryData(make_case(), batch_size=2, workers=0, seed=17)

        with tempfile.TemporaryDirectory() as directory:
            first = make_trainer(
                output_dir=Path(directory) / "resume",
                accelerator="cpu",
                devices=1,
                max_epochs=1,
            )
            first.fit(module(), datamodule=data())
            resumed_model = module()
            resumed = make_trainer(
                output_dir=Path(directory) / "resume",
                accelerator="cpu",
                devices=1,
                max_epochs=2,
            )
            resumed.fit(
                resumed_model,
                datamodule=data(),
                ckpt_path=Path(directory) / "resume" / "checkpoints" / "last.ckpt",
            )
            full_model = module()
            full = make_trainer(
                output_dir=Path(directory) / "full",
                accelerator="cpu",
                devices=1,
                max_epochs=2,
            )
            full.fit(full_model, datamodule=data())
            torch.testing.assert_close(
                resumed_model.model.weight, full_model.model.weight
            )
            self.assertEqual(
                resumed.optimizers[0].param_groups[0]["lr"],
                full.optimizers[0].param_groups[0]["lr"],
            )

    def test_joint_training_rejects_warp_only_model(self):
        """This test aims to verify that joint training rejects a model left in transport-only mode.

        Test ID: TR08
        Given: A model whose warp_only flag is true.
        When: Construct the joint-training module.
        Expect: A ValueError identifies warp_only.
        Why: Joint training must not silently leave the operator core unused.
        """
        model = TransportModel()
        model.warp_only = True
        with self.assertRaisesRegex(ValueError, "warp_only=False"):
            RolloutTraining(model, loss="mse")

    def test_unknown_loss_is_rejected(self):
        """This test aims to verify that joint training rejects an unknown loss name.

        Test ID: TR09
        Given: A scalar model and an unrecognized loss name.
        When: Construct the training module.
        Expect: A ValueError lists the available losses.
        Why: A configuration typo must not silently select another objective.
        """
        with self.assertRaisesRegex(ValueError, "relative_l2 or mse"):
            RolloutTraining(ScaleModel(), loss="l2")

    def test_two_rank_training_shards_and_synchronizes(self):
        """This test aims to verify that two Lightning workers shard data and synchronize updates.

        Test ID: TR10
        Given: Four training trajectories, two CPU ranks and two epochs.
        When: Train with a rank-aware data module and record sampler indices and weights.
        Expect: Each epoch covers every trajectory once and the ranks finish with equal weights.
        Why: Distributed training must not repeat samples or diverge between workers.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranks.json"
            module = RolloutTraining(ScaleModel(), loss="mse", checkpoint_steps=True)
            run = trainer(
                accelerator="cpu",
                devices=2,
                strategy="ddp_fork",
                max_epochs=2,
                callbacks=[RecordEpochs(path)],
            )
            run.fit(
                module,
                datamodule=TrajectoryData(
                    make_case(), batch_size=1, workers=0, seed=17
                ),
            )
            recorded = json.loads(path.read_text())
            for epoch in recorded["epochs"]:
                self.assertCountEqual(epoch[0] + epoch[1], range(4))
            self.assertNotEqual(recorded["epochs"][0], recorded["epochs"][1])
            self.assertAlmostEqual(
                recorded["weights"][0], recorded["weights"][1], places=7
            )
