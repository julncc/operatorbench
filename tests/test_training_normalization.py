"""Check scaling and physical metrics in the Lightning training module."""

from io import BytesIO
import math
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from operatorbench.training.rollout_training import RolloutTraining


class LatestFrame(nn.Module):
    """Return the latest two-channel frame and record the model input."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.last_input = None

    def forward(self, inputs):
        self.last_input = inputs.detach().clone()
        return inputs[:, -2:] * self.weight


class TrainingNormalizationTests(unittest.TestCase):
    def make_module(self, scale=None):
        return RolloutTraining(
            LatestFrame(),
            loss="mse",
            checkpoint_steps=False,
            normalization_scale=scale,
        )

    def test_training_uses_normalized_history(self):
        """This test aims to verify that training sends normalized histories to the model.

        Test ID: TN01
        Given: A physical history with channel values two and four and scales two and four.
        When: Run one training step.
        Expect: The model receives the values one and one.
        Why: Field magnitude must be reduced before it reaches the model.
        """
        module = self.make_module(torch.tensor([2.0, 4.0]))
        context = torch.tensor([[[[[2.0, 4.0]]]]])
        with patch.object(module, "log"):
            module.training_step((context, context), 0)
        torch.testing.assert_close(
            module.model.last_input.flatten(), torch.tensor([1.0, 1.0])
        )

    def test_training_loss_uses_normalized_targets(self):
        """This test aims to verify that the training loss uses normalized targets.

        Test ID: TN02
        Given: A two-channel physical history of two and four and target of four and eight.
        When: Compute MSE with channel scales two and four.
        Expect: The loss is one, from a normalized prediction of one and target of two.
        Why: Inputs and targets must use the same units throughout the rollout.
        """
        module = self.make_module(torch.tensor([2.0, 4.0]))
        context = torch.tensor([[[[[2.0, 4.0]]]]])
        target = torch.tensor([[[[[4.0, 8.0]]]]])
        with patch.object(module, "log"):
            loss = module.training_step((context, target), 0)
        torch.testing.assert_close(loss, torch.tensor(1.0))

    def test_normalized_training_keeps_gradients(self):
        """This test aims to verify that normalized training propagates gradients.

        Test ID: TN09
        Given: A model predicting the normalized latest frame with a learnable multiplier.
        When: Differentiate the normalized training MSE.
        Expect: The model multiplier's gradient is minus two.
        Why: Scaling the data must not detach the model from its training objective.
        """
        module = self.make_module(torch.tensor([2.0, 4.0]))
        context = torch.tensor([[[[[2.0, 4.0]]]]])
        target = torch.tensor([[[[[4.0, 8.0]]]]])
        with patch.object(module, "log"):
            module.training_step((context, target), 0).backward()
        torch.testing.assert_close(module.model.weight.grad, torch.tensor(-2.0))

    def test_lightning_updates_model_with_normalized_data(self):
        """This test aims to verify that Lightning trains with normalized trajectories.

        Test ID: TN10
        Given: A model, physical training batch and two training-fitted channel scales.
        When: Run one Lightning training epoch.
        Expect: The model weight increases toward the larger normalized target.
        Why: Normalization must work through a real optimizer step, not only a direct call.
        """
        module = self.make_module(torch.tensor([2.0, 4.0]))
        context = torch.tensor([[[[[2.0, 4.0]]]]])
        target = torch.tensor([[[[[4.0, 8.0]]]]])
        loader = DataLoader(TensorDataset(context, target), batch_size=1)
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(module, train_dataloaders=loader)
        self.assertGreater(float(module.model.weight.detach()), 1.0)

    def test_validation_relative_error_uses_physical_units(self):
        """This test aims to verify that validation relative L2 uses physical fields.

        Test ID: TN03
        Given: Physical prediction (two, zero), target (zero, eight) and scales two and four.
        When: Evaluate the validation batch and finish its epoch reduction.
        Expect: The reported relative L2 is sqrt(68)/8.
        Why: Separate channel scales otherwise change the combined relative error.
        """
        module = self.make_module(torch.tensor([2.0, 4.0]))
        context = torch.tensor([[[[[2.0, 0.0]]]]])
        target = torch.tensor([[[[[0.0, 8.0]]]]])
        with patch.object(module, "log_dict") as log:
            module.on_validation_epoch_start()
            module.validation_step((context, target), 0)
            module.on_validation_epoch_end()
        metrics = log.call_args.args[0]
        torch.testing.assert_close(
            metrics["val/relative_l2_full"],
            torch.tensor(math.sqrt(68) / 8, dtype=torch.float64),
        )

    def test_test_relative_error_uses_physical_units(self):
        """This test aims to verify that test relative L2 uses physical fields.

        Test ID: TN04
        Given: Physical prediction (two, zero), target (zero, eight) and scales two and four.
        When: Evaluate the test batch and finish its epoch reduction.
        Expect: The reported relative L2 is sqrt(68)/8.
        Why: Test metrics must remain comparable to the physical numerical solution.
        """
        module = self.make_module(torch.tensor([2.0, 4.0]))
        context = torch.tensor([[[[[2.0, 0.0]]]]])
        target = torch.tensor([[[[[0.0, 8.0]]]]])
        with patch.object(module, "log_dict") as log:
            module.on_test_epoch_start()
            module.test_step((context, target), 0)
            module.on_test_epoch_end()
        metrics = log.call_args.args[0]
        torch.testing.assert_close(
            metrics["test/relative_l2_full"],
            torch.tensor(math.sqrt(68) / 8, dtype=torch.float64),
        )

    def test_scale_is_saved_in_checkpoint_state(self):
        """This test aims to verify that the scale is saved in Lightning module state.

        Test ID: TN05
        Given: A training module with scales two and four.
        When: Save and restore its state into a module with the same channel count.
        Expect: The restored scale is two and four.
        Why: Later model evaluation needs the scale used during training.
        """
        module = self.make_module(torch.tensor([2.0, 4.0]))
        file = BytesIO()
        torch.save(module.state_dict(), file)
        file.seek(0)
        restored = self.make_module(torch.ones(2))
        restored.load_state_dict(torch.load(file, weights_only=True))
        torch.testing.assert_close(
            restored.normalization_scale, torch.tensor([2.0, 4.0])
        )

    def test_constructor_owns_scale(self):
        """This test aims to verify that the training module owns its supplied scale.

        Test ID: TN06
        Given: A scale tensor supplied to a training module.
        When: Change the caller's scale tensor afterwards.
        Expect: The module retains its original values.
        Why: External mutation must not silently change a run's normalization.
        """
        scale = torch.tensor([2.0, 4.0])
        module = self.make_module(scale)
        scale[0] = 20
        torch.testing.assert_close(module.normalization_scale, torch.tensor([2.0, 4.0]))

    def test_rejects_nonpositive_scale(self):
        """This test aims to verify that training rejects a nonpositive normalization scale.

        Test ID: TN07
        Given: One positive channel scale and one zero channel scale.
        When: Construct the training module.
        Expect: A ValueError identifies the invalid scale.
        Why: Normalization requires a positive divisor for every channel.
        """
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            self.make_module(torch.tensor([2.0, 0.0]))

    def test_validation_does_not_refit_scale(self):
        """This test aims to verify that validation never changes the training scale.

        Test ID: TN08
        Given: Training scales two and four and a validation target with magnitude one hundred.
        When: Evaluate that validation target.
        Expect: The saved scale remains two and four.
        Why: Validation values must not influence training-fitted statistics.
        """
        module = self.make_module(torch.tensor([2.0, 4.0]))
        context = torch.tensor([[[[[2.0, 4.0]]]]])
        target = torch.tensor([[[[[100.0, 100.0]]]]])
        with patch.object(module, "log"):
            module.validation_step((context, target), 0)
        torch.testing.assert_close(module.normalization_scale, torch.tensor([2.0, 4.0]))
