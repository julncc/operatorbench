"""Check step losses, autoregressive rollout and its loss components."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

from operatorbench.training.losses import rollout_loss, step_loss
from operatorbench.training.rollout import Rollout, rollout
from operatorbench.training.metrics import relative_l2_full
from operatorbench.models import FNO2d, LSNO, SNO

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "lsno-bench-github" / "lsno-bench")
)
from lsno_bench import train as reference


class ToyTransport(nn.Module):
    """A differentiable one-channel predictor with transport-style outputs."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.8))
        self.core = nn.Identity()
        self.w_align = 0.2

    def forward(self, history):
        aligned = history[:, -1:] * 0.9
        prediction = aligned * self.weight
        return prediction, {"z_last": aligned, "reg": 0.03 * self.weight.square()}


class LatestPlusOne(nn.Module):
    def forward(self, history):
        return history[:, -1:] + 1


def sample():
    context = torch.tensor([1.0, 2.0, 2.0, 3.0]).reshape(2, 2, 1, 1, 1)
    targets = torch.tensor([3.0, 4.0, 4.0, 5.0]).reshape(2, 2, 1, 1, 1)
    return context, targets


def small_lsno():
    model = LSNO(
        2,
        1,
        8,
        core_width=2,
        core_layers=1,
        warp_flows=1,
        warp_width=2,
        warp_modes=2,
        warp_layers=1,
        warp_sigma=0.5,
        warp_steps=1,
    )
    with torch.no_grad():
        model.warp.proj[-1].weight.normal_(0, 0.01)
        model.core.proj[-1].weight.normal_(0, 0.01)
    return model


class StepLossTests(unittest.TestCase):
    def test_relative_l2_has_the_expected_prediction_gradient(self):
        """This test aims to verify that step_loss differentiates the relative L2 objective.

        Test ID: LO39
        Given: Predictions [2, 5] and targets [4, 10] for two scalar frames.
        When: Backpropagate the mean per-sample relative L2 loss.
        Expect: Prediction gradients are [-1/8, -1/20].
        Why: Reusing the evaluation metric must preserve gradients for training.
        """
        prediction = torch.tensor([2.0, 5.0]).reshape(2, 1, 1, 1).requires_grad_()
        target = torch.tensor([4.0, 10.0]).reshape_as(prediction)
        step_loss(prediction, target, "relative_l2").backward()
        expected = torch.tensor([-1 / 8, -1 / 20]).reshape_as(prediction)
        torch.testing.assert_close(prediction.grad, expected)

    def test_relative_l2_rejects_overflowing_target_norm(self):
        """This test aims to verify that step_loss rejects an overflowing target norm.

        Test ID: LO29
        Given: Finite float32 values whose combined L2 norm overflows.
        When: Compute relative_l2.
        Expect: A ValueError reports a nonfinite metric result.
        Why: Dividing by infinity would report a misleading relative error.
        """
        target = torch.full((1, 1, 1, 2), torch.finfo(torch.float32).max)
        with self.assertRaisesRegex(ValueError, "metric result must be finite"):
            step_loss(target, target, "relative_l2")

    def test_nonfinite_targets_are_rejected(self):
        """This test aims to verify that step_loss rejects nonfinite target values.

        Test ID: LO30
        Given: A target frame containing NaN.
        When: Compute MSE.
        Expect: A ValueError identifies the target.
        Why: Invalid training data must not silently produce an unusable loss.
        """
        target = torch.full((1, 1, 1, 1), float("nan"))
        with self.assertRaisesRegex(ValueError, "target must contain finite"):
            step_loss(torch.ones_like(target), target, "mse")

    def test_relative_l2_averages_individual_sample_ratios(self):
        """This test aims to verify that step_loss averages per-sample relative L2 ratios.

        Test ID: LO01
        Given: Two targets [3, 4] and [0, 2], with errors [3, 4] and [0, 1].
        When: Compute relative_l2 for the batch.
        Expect: The loss is (1 + 0.5) / 2 = 0.75.
        Why: A batch-wide norm would weight samples differently.
        """
        target = torch.tensor([3.0, 4.0, 0.0, 2.0]).reshape(2, 1, 1, 2)
        prediction = torch.tensor([6.0, 8.0, 0.0, 3.0]).reshape_as(target)
        torch.testing.assert_close(
            step_loss(prediction, target, "relative_l2"), torch.tensor(0.75)
        )

    def test_mse_averages_all_elements(self):
        """This test aims to verify that step_loss averages squared errors over the batch and pixels.

        Test ID: LO02
        Given: Four errors with values 1, 2, 3 and 4.
        When: Compute mse.
        Expect: The loss is (1 + 4 + 9 + 16) / 4 = 7.5.
        Why: The reduction must match the MSE training objective.
        """
        prediction = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(2, 1, 1, 2)
        actual = step_loss(prediction, torch.zeros_like(prediction), "mse")
        torch.testing.assert_close(actual, torch.tensor(7.5))

    def test_relative_l2_matches_reference(self):
        """This test aims to verify that step_loss matches the reference relative L2 loss.

        Test ID: LO03
        Given: A nonzero batch of multichannel target frames and predictions.
        When: Compute both implementations' relative L2 losses.
        Expect: The losses agree.
        Why: Full FNO-protocol training uses the per-sample relative norm.
        """
        target = torch.arange(1.0, 25.0).reshape(2, 3, 2, 2)
        prediction = target * 0.7 + 0.1
        actual = step_loss(prediction, target, "relative_l2")
        expected = reference.step_loss(prediction, target, "fno")
        torch.testing.assert_close(actual, expected)

    def test_mse_matches_reference(self):
        """This test aims to verify that step_loss matches the reference MSE loss.

        Test ID: LO04
        Given: A batch of multichannel target frames and predictions.
        When: Compute both implementations' MSE losses.
        Expect: The losses agree.
        Why: Full PDEBench-protocol training uses elementwise mean squared error.
        """
        target = torch.arange(1.0, 25.0).reshape(2, 3, 2, 2)
        prediction = target * 0.7 + 0.1
        actual = step_loss(prediction, target, "mse")
        expected = reference.step_loss(prediction, target, "pdebench")
        torch.testing.assert_close(actual, expected)

    def test_relative_l2_rejects_zero_target(self):
        """This test aims to verify that step_loss rejects a zero relative L2 denominator.

        Test ID: LO05
        Given: One nonzero and one zero target frame.
        When: Compute relative_l2.
        Expect: A ValueError identifies the zero target norm.
        Why: Relative error is undefined for a zero target.
        """
        target = torch.tensor([1.0, 0.0]).reshape(2, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "nonzero reference norm"):
            step_loss(torch.ones_like(target), target, "relative_l2")

    def test_unknown_loss_is_rejected(self):
        """This test aims to verify that step_loss rejects an unknown loss name.

        Test ID: LO06
        Given: A prediction and target with an unrecognized loss name.
        When: Compute the loss.
        Expect: A ValueError lists the supported loss names.
        Why: A misspelled loss must not silently become MSE.
        """
        with self.assertRaisesRegex(ValueError, "relative_l2 or mse"):
            step_loss(torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1), "l2")

    def test_mismatched_shapes_are_rejected(self):
        """This test aims to verify that step_loss rejects mismatched prediction and target shapes.

        Test ID: LO07
        Given: A two-sample prediction and a one-sample target.
        When: Compute mse.
        Expect: A ValueError requires identical shapes.
        Why: Broadcasting must not silently change the sample-wise objective.
        """
        with self.assertRaisesRegex(ValueError, "same shape"):
            step_loss(torch.ones(2, 1, 1, 1), torch.ones(1, 1, 1, 1), "mse")

    def test_mismatched_dtypes_are_rejected(self):
        """This test aims to verify that step_loss rejects different tensor dtypes.

        Test ID: LO08
        Given: A float32 prediction and a float64 target.
        When: Compute mse.
        Expect: A ValueError identifies the dtype requirement.
        Why: Implicit promotion can change precision and performance.
        """
        with self.assertRaisesRegex(ValueError, "same dtype and device"):
            step_loss(
                torch.ones(1, 1, 1, 1),
                torch.ones(1, 1, 1, 1, dtype=torch.float64),
                "mse",
            )


class RolloutTests(unittest.TestCase):
    def test_rollout_does_not_change_model_training_mode(self):
        """This test aims to verify that rollout leaves the model's training mode unchanged.

        Test ID: LO33
        Given: A model in evaluation mode.
        When: Forecast one frame.
        Expect: The model remains in evaluation mode.
        Why: Callers control whether evaluation or training behavior is active.
        """
        model = LatestPlusOne().eval()
        rollout(model, torch.ones(1, 1, 1, 1, 1), 1)
        self.assertFalse(model.training)

    def test_no_grad_context_is_respected(self):
        """This test aims to verify that rollout respects an enclosing no_grad context.

        Test ID: LO34
        Given: A parameterized model and a context frame.
        When: Forecast inside torch.no_grad.
        Expect: The prediction does not require gradients.
        Why: Evaluation should not retain an autograd graph.
        """
        with torch.no_grad():
            result = rollout(ToyTransport(), torch.ones(1, 1, 1, 1, 1), 1)
        self.assertFalse(result.predictions.requires_grad)

    def test_auxiliary_without_velocity_penalty_is_rejected(self):
        """This test aims to verify that rollout requires reg in auxiliary output.

        Test ID: LO35
        Given: A model returning a prediction and an empty auxiliary dictionary.
        When: Forecast one frame.
        Expect: A ValueError identifies the missing reg field.
        Why: A missing model penalty must not be silently replaced by zero.
        """
        with self.assertRaisesRegex(ValueError, "must contain reg"):
            rollout(lambda x: (x, {}), torch.ones(1, 1, 1, 1, 1), 1)

    def test_nonfinite_velocity_penalty_is_rejected(self):
        """This test aims to verify that rollout rejects a nonfinite velocity penalty.

        Test ID: LO36
        Given: A model returning a valid frame and a NaN reg penalty.
        When: Forecast one frame.
        Expect: A ValueError identifies velocity.
        Why: A nonfinite regularizer must not reach an optimizer update.
        """
        model = lambda x: (x, {"reg": x.new_tensor(float("nan"))})
        with self.assertRaisesRegex(ValueError, "velocity must contain finite"):
            rollout(model, torch.ones(1, 1, 1, 1, 1), 1)

    def test_nonfinite_predictions_are_rejected(self):
        """This test aims to verify that rollout rejects nonfinite model predictions.

        Test ID: LO31
        Given: A model that returns infinite values.
        When: Forecast a frame.
        Expect: A ValueError identifies the predictions.
        Why: Invalid forecasts must not silently enter metrics or optimizer updates.
        """
        with self.assertRaisesRegex(ValueError, "predictions must contain finite"):
            rollout(
                lambda x: torch.full_like(x, float("inf")), torch.ones(1, 1, 1, 1, 1), 1
            )

    def test_nonfinite_prediction_reports_first_forecast_step(self):
        """This test aims to verify that rollout reports the earliest nonfinite forecast step.

        Test ID: LO40
        Given: Two trajectories whose predictions become nonfinite on steps three and two.
        When: Forecast four frames after two history frames.
        Expect: The error identifies step two, trajectory frame three and batch sample one.
        Why: The first failure helps distinguish an immediate model error from rollout instability.
        """

        class FailingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.step = 0

            def forward(self, history):
                self.step += 1
                result = torch.ones_like(history[:, -1:])
                if self.step == 2:
                    result[1] = float("inf")
                if self.step == 3:
                    result[0] = float("nan")
                return result

        context = torch.ones(2, 2, 1, 1, 1)
        with self.assertRaisesRegex(
            ValueError,
            r"forecast step 2, trajectory frame 3 \(zero-based\), "
            r"batch sample 1 \(zero-based\), NaN=0, Inf=1",
        ):
            rollout(FailingModel(), context, 4)

    def test_nonfinite_prediction_reports_nan_count(self):
        """This test aims to verify that rollout reports NaNs in the first invalid frame.

        Test ID: LO41
        Given: One predicted frame containing two NaNs and one finite value.
        When: Forecast the first frame.
        Expect: The error reports NaN=2 and Inf=0.
        Why: The traceback must distinguish NaNs from infinities when diagnosing a failure.
        """
        context = torch.ones(1, 1, 1, 3, 1)

        def model(history):
            return torch.tensor([[[[float("nan"), 1.0, float("nan")]]]])

        with self.assertRaisesRegex(ValueError, r"NaN=2, Inf=0"):
            rollout(model, context, 1)

    def test_predictions_feed_back_into_history(self):
        """This test aims to verify that rollout feeds each prediction into the next step.

        Test ID: LO09
        Given: Context [1, 2] and a model that adds one to its latest input.
        When: Forecast three frames.
        Expect: Predictions are [3, 4, 5].
        Why: Full rollout uses model feedback rather than future true frames.
        """
        context = torch.tensor([1.0, 2.0]).reshape(1, 2, 1, 1, 1)
        result = rollout(LatestPlusOne(), context, 3)
        torch.testing.assert_close(
            result.predictions.flatten(), torch.tensor([3.0, 4.0, 5.0])
        )

    def test_history_channels_are_ordered_by_time_then_component(self):
        """This test aims to verify that rollout packs history channels in temporal order.

        Test ID: LO10
        Given: Two frames with components [1, 2] and [3, 4].
        When: Forecast using a model that records its input channels.
        Expect: The model receives channels [1, 2, 3, 4].
        Why: Mixing time and field components changes the model input.
        """

        class RecordInput(nn.Module):
            def forward(self, history):
                self.seen = history.detach().clone()
                return history[:, -2:]

        model = RecordInput()
        context = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(1, 2, 1, 1, 2)
        rollout(model, context, 1)
        torch.testing.assert_close(
            model.seen.flatten(), torch.tensor([1.0, 2.0, 3.0, 4.0])
        )

    def test_rollout_matches_reference_predictions(self):
        """This test aims to verify that rollout matches reference autoregressive predictions.

        Test ID: LO11
        Given: Identical toy transport models and a two-frame context batch.
        When: Forecast two steps in both implementations.
        Expect: The prediction tensors agree.
        Why: The reference rollout defines history updates and frame ordering.
        """
        context, targets = sample()
        model = ToyTransport()
        actual = rollout(model, context, 2).predictions
        expected, _ = reference.rollout(model, context, 2)
        torch.testing.assert_close(actual, expected)

    def test_rollout_gradient_flows_through_feedback(self):
        """This test aims to verify that rollout retains gradients through earlier predictions.

        Test ID: LO12
        Given: A scalar-weight model forecasting two steps from a context value of one.
        When: Differentiate only its final prediction with respect to the weight.
        Expect: The derivative is twice the weight.
        Why: Detaching feedback would change the full-rollout gradient.
        """

        class Multiply(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(2.0))

            def forward(self, history):
                return self.weight * history[:, -1:]

        model = Multiply()
        result = rollout(model, torch.ones(1, 1, 1, 1, 1), 2)
        result.predictions[:, -1].sum().backward()
        torch.testing.assert_close(model.weight.grad, torch.tensor(4.0))

    def test_checkpointed_predictions_match(self):
        """This test aims to verify that checkpointed rollout preserves predictions.

        Test ID: LO13
        Given: Identical transport models and context.
        When: Roll out with and without activation checkpointing.
        Expect: Both prediction sequences agree.
        Why: Checkpointing must only change how activations are stored.
        """
        context, _ = sample()
        model = ToyTransport()
        torch.testing.assert_close(
            rollout(model, context, 2, checkpoint_steps=True).predictions,
            rollout(model, context, 2).predictions,
        )

    def test_checkpointed_gradient_matches(self):
        """This test aims to verify that checkpointed rollout preserves gradients.

        Test ID: LO14
        Given: Identical transport models and target frames.
        When: Backpropagate a rollout loss with and without checkpointing.
        Expect: Their weight gradients agree.
        Why: Recomputing model steps must not change the training update.
        """
        context, targets = sample()
        first, second = ToyTransport(), ToyTransport()
        regular = rollout(first, context, 2)
        checked = rollout(second, context, 2, checkpoint_steps=True)
        rollout_loss(regular, targets, "mse", alignment_weight=0.2).total.backward()
        rollout_loss(checked, targets, "mse", alignment_weight=0.2).total.backward()
        torch.testing.assert_close(first.weight.grad, second.weight.grad)

    def test_nonpositive_steps_are_rejected(self):
        """This test aims to verify that rollout requires at least one forecast step.

        Test ID: LO15
        Given: A context and zero or negative step counts.
        When: Request a rollout.
        Expect: Each count raises ValueError.
        Why: A rollout without a prediction cannot define a forecast loss.
        """
        for steps in (0, -1):
            with (
                self.subTest(steps=steps),
                self.assertRaisesRegex(ValueError, "positive"),
            ):
                rollout(LatestPlusOne(), torch.ones(1, 1, 1, 1, 1), steps)

    def test_noninteger_steps_are_rejected(self):
        """This test aims to verify that rollout requires an integer step count.

        Test ID: LO16
        Given: Boolean, fractional and string step counts.
        When: Request a rollout.
        Expect: Each count raises TypeError.
        Why: Forecast horizons must not be silently coerced.
        """
        for steps in (True, 1.5, "2"):
            with (
                self.subTest(steps=steps),
                self.assertRaisesRegex(TypeError, "integer"),
            ):
                rollout(LatestPlusOne(), torch.ones(1, 1, 1, 1, 1), steps)

    def test_wrong_output_shape_is_rejected(self):
        """This test aims to verify that rollout rejects a model with the wrong output channel count.

        Test ID: LO17
        Given: A one-channel context and a model predicting two channels.
        When: Forecast one frame.
        Expect: A ValueError identifies the prediction shape.
        Why: Feedback must represent the same physical field as the context.
        """
        with self.assertRaisesRegex(ValueError, "prediction must have shape"):
            rollout(lambda x: torch.cat((x, x), 1), torch.ones(1, 1, 1, 1, 1), 1)


class RolloutLossTests(unittest.TestCase):
    def test_target_shape_must_match_forecast(self):
        """This test aims to verify that rollout_loss rejects a target with the wrong horizon.

        Test ID: LO37
        Given: Two predicted frames and one target frame.
        When: Compute a rollout loss.
        Expect: A ValueError requires identical prediction and target shapes.
        Why: Broadcasting must not silently repeat a target over forecast steps.
        """
        result = Rollout(torch.ones(1, 2, 1, 1, 1), None, torch.zeros(2))
        with self.assertRaisesRegex(ValueError, "same shape"):
            rollout_loss(result, torch.ones(1, 1, 1, 1, 1), "mse")

    def test_negative_alignment_weight_is_rejected(self):
        """This test aims to verify that rollout_loss rejects a negative alignment weight.

        Test ID: LO38
        Given: A rollout with alignment fields and an alignment weight of minus one.
        When: Compute the rollout loss.
        Expect: A ValueError requires a nonnegative alignment weight.
        Why: A negative penalty would reward alignment error.
        """
        prediction = torch.ones(1, 1, 1, 1, 1)
        result = Rollout(prediction, prediction, torch.zeros(1))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            rollout_loss(result, prediction, "mse", alignment_weight=-1)

    def test_adam_update_matches_reference(self):
        """This test aims to verify that rollout_loss leads to the reference Adam update.

        Test ID: LO32
        Given: Identical toy transport models, targets and Adam optimizers.
        When: Backpropagate each relative L2 rollout objective and step once.
        Expect: The updated weights agree.
        Why: The implemented objective should produce the same first training update.
        """
        context, targets = sample()
        first, second = ToyTransport(), ToyTransport()
        actual_optimizer = torch.optim.Adam(first.parameters(), lr=0.01)
        reference_optimizer = torch.optim.Adam(second.parameters(), lr=0.01)
        result = rollout(first, context, 2)
        actual = rollout_loss(
            result, targets, "relative_l2", alignment_weight=first.w_align
        )
        actual.total.backward()
        actual_optimizer.step()
        old = reference.CKPT
        reference.CKPT = False
        try:
            _, expected = reference.rollout(
                second, context, 2, targets, "fno", train=True
            )
            expected.backward()
        finally:
            reference.CKPT = old
        reference_optimizer.step()
        torch.testing.assert_close(first.weight, second.weight)

    def test_real_models_produce_rollouts(self):
        """This test aims to verify that rollout accepts the package's three model outputs.

        Test ID: LO25
        Given: Small FNO, SNO and LSNO models with two history frames.
        When: Forecast two frames with each model.
        Expect: Each result has shape (1, 2, 8, 8, 1).
        Why: The shared rollout must work for tensor-only and transport outputs.
        """
        context = torch.randn(1, 2, 8, 8, 1)
        models = (
            FNO2d(
                in_channels=2,
                out_channels=1,
                hidden_channels=4,
                n_modes=(4, 4),
                n_layers=1,
            ),
            SNO(2, 1, 8, hidden_channels=4, n_layers=1),
            small_lsno(),
        )
        for model in models:
            with self.subTest(model=type(model).__name__):
                self.assertEqual(
                    rollout(model, context, 2).predictions.shape, (1, 2, 8, 8, 1)
                )

    def test_lsno_rollout_loss_matches_reference_mse(self):
        """This test aims to verify that rollout_loss matches the reference with an LSNO model.

        Test ID: LO26
        Given: A small LSNO with nonzero transport and correction weights and two forecast targets.
        When: Compute its full MSE rollout objective with both implementations.
        Expect: The objectives agree within float32 tolerance.
        Why: Real transport outputs must combine with task and alignment losses correctly.
        """
        torch.manual_seed(21)
        model = small_lsno()
        context = torch.randn(2, 2, 8, 8, 1)
        targets = torch.randn(2, 2, 8, 8, 1)
        result = rollout(model, context, 2)
        actual = rollout_loss(
            result, targets, "mse", alignment_weight=model.w_align
        ).total
        old = reference.CKPT
        reference.CKPT = False
        try:
            _, expected = reference.rollout(
                model, context, 2, targets, "pdebench", train=True
            )
        finally:
            reference.CKPT = old
        torch.testing.assert_close(actual, expected)

    def test_lsno_checkpointed_gradients_match_reference(self):
        """This test aims to verify that checkpointed LSNO rollout matches reference gradients.

        Test ID: LO27
        Given: Identical small LSNO models with nonzero weights, contexts and targets.
        When: Backpropagate checkpointed and reference relative L2 rollout losses.
        Expect: Corresponding parameter gradients agree within float32 tolerance.
        Why: Memory-saving recomputation must preserve full Lagrangian training gradients.
        """
        torch.manual_seed(22)
        model = small_lsno()
        other = deepcopy(model)
        context = torch.randn(1, 2, 8, 8, 1)
        targets = torch.randn(1, 2, 8, 8, 1)
        result = rollout(model, context, 2, checkpoint_steps=True)
        rollout_loss(
            result, targets, "relative_l2", alignment_weight=model.w_align
        ).total.backward()
        old = reference.CKPT
        reference.CKPT = False
        try:
            _, loss = reference.rollout(other, context, 2, targets, "fno", train=True)
            loss.backward()
        finally:
            reference.CKPT = old
        for (name, actual), (_, expected) in zip(
            model.named_parameters(), other.named_parameters()
        ):
            with self.subTest(parameter=name):
                torch.testing.assert_close(
                    actual.grad, expected.grad, rtol=1e-4, atol=1e-6
                )

    def test_transport_pretraining_uses_task_and_velocity_without_alignment(self):
        """This test aims to verify that rollout_loss supports the transport-only objective.

        Test ID: LO28
        Given: A transport-only LSNO, one target frame and zero alignment weight.
        When: Compute its one-step relative L2 objective.
        Expect: The total equals the reference task loss plus the velocity penalty.
        Why: Transport pretraining does not add a separate alignment term.
        """
        torch.manual_seed(23)
        model = small_lsno()
        model.warp_only = True
        context = torch.randn(1, 2, 8, 8, 1)
        targets = torch.randn(1, 1, 8, 8, 1)
        result = rollout(model, context, 1)
        loss = rollout_loss(result, targets, "relative_l2")
        inputs = context.permute(0, 1, 4, 2, 3).reshape(1, 2, 8, 8)
        prediction, auxiliary = model(inputs)
        target = targets[:, 0].permute(0, 3, 1, 2)
        expected = reference.step_loss(prediction, target, "fno") + auxiliary["reg"]
        torch.testing.assert_close(loss.total, expected)

    def test_task_losses_are_per_step_and_total_is_their_sum(self):
        """This test aims to verify that rollout_loss sums batch-mean task losses over steps.

        Test ID: LO18
        Given: Predictions [1, 3] and targets [2, 5] for one trajectory.
        When: Compute MSE rollout loss.
        Expect: Task losses are [1, 4] and the total is 5.
        Why: Full-protocol training sums the step objectives before backpropagation.
        """
        result = Rollout(
            torch.tensor([1.0, 3.0]).reshape(1, 2, 1, 1, 1), None, torch.zeros(2)
        )
        targets = torch.tensor([2.0, 5.0]).reshape_as(result.predictions)
        loss = rollout_loss(result, targets, "mse")
        torch.testing.assert_close(loss.task, torch.tensor([1.0, 4.0]))
        torch.testing.assert_close(loss.total, torch.tensor(5.0))

    def test_alignment_and_velocity_are_weighted_once(self):
        """This test aims to verify that rollout_loss combines the weighted transport terms.

        Test ID: LO19
        Given: Predictions [1, 3], aligned fields [2, 4], targets [3, 6], penalties [0.1, 0.2] and alignment weight 0.5.
        When: Compute MSE rollout loss.
        Expect: Alignment losses are [0.5, 2], velocity remains [0.1, 0.2] and total is 15.8.
        Why: The alignment weight and the model's velocity weight must each be applied once.
        """
        prediction = torch.tensor([1.0, 3.0]).reshape(1, 2, 1, 1, 1)
        result = Rollout(
            prediction,
            torch.tensor([2.0, 4.0]).reshape_as(prediction),
            torch.tensor([0.1, 0.2]),
        )
        targets = torch.tensor([3.0, 6.0]).reshape_as(prediction)
        loss = rollout_loss(result, targets, "mse", alignment_weight=0.5)
        torch.testing.assert_close(loss.alignment, torch.tensor([0.5, 2.0]))
        torch.testing.assert_close(loss.velocity, torch.tensor([0.1, 0.2]))
        torch.testing.assert_close(loss.total, torch.tensor(15.8))

    def test_loss_matches_reference(self):
        """This test aims to verify that rollout_loss matches the reference joint objective.

        Test ID: LO20
        Given: Identical transport models, contexts and targets with nonzero values.
        When: Compute each full relative L2 rollout objective.
        Expect: The total losses agree.
        Why: Task, alignment and velocity terms must match the full training recipe.
        """
        context, targets = sample()
        model = ToyTransport()
        result = rollout(model, context, 2)
        actual = rollout_loss(
            result, targets, "relative_l2", alignment_weight=model.w_align
        ).total
        old = reference.CKPT
        reference.CKPT = False
        try:
            _, expected = reference.rollout(
                model, context, 2, targets, "fno", train=True
            )
        finally:
            reference.CKPT = old
        torch.testing.assert_close(actual, expected)

    def test_gradient_matches_reference(self):
        """This test aims to verify that rollout_loss matches the reference joint gradient.

        Test ID: LO21
        Given: Identical transport models, contexts and targets.
        When: Backpropagate both full relative L2 rollout objectives.
        Expect: The model weight gradients agree.
        Why: Matching scalar losses alone does not establish the same training update.
        """
        context, targets = sample()
        first, second = ToyTransport(), ToyTransport()
        result = rollout(first, context, 2)
        rollout_loss(
            result, targets, "relative_l2", alignment_weight=first.w_align
        ).total.backward()
        old = reference.CKPT
        reference.CKPT = False
        try:
            _, loss = reference.rollout(second, context, 2, targets, "fno", train=True)
            loss.backward()
        finally:
            reference.CKPT = old
        torch.testing.assert_close(first.weight.grad, second.weight.grad)

    def test_full_relative_metric_is_distinct_from_summed_step_loss(self):
        """This test aims to verify that the whole-rollout metric differs from summed per-step losses.

        Test ID: LO22
        Given: Predictions [1, 3] and targets [2, 5] for one trajectory.
        When: Compute both the full relative metric and the summed step loss.
        Expect: The full metric is sqrt(5 / 29) and the sum is 0.9.
        Why: Training and evaluation reductions must not be confused.
        """
        prediction = torch.tensor([1.0, 3.0]).reshape(1, 2, 1, 1, 1)
        targets = torch.tensor([2.0, 5.0]).reshape_as(prediction)
        result = Rollout(prediction, None, torch.zeros(2))
        torch.testing.assert_close(
            relative_l2_full(prediction, targets), torch.tensor((5 / 29) ** 0.5)
        )
        torch.testing.assert_close(
            rollout_loss(result, targets, "relative_l2").total, torch.tensor(0.9)
        )

    def test_nonzero_alignment_requires_alignment_output(self):
        """This test aims to verify that rollout_loss requires alignment fields when weighted.

        Test ID: LO23
        Given: An FNO-like rollout without alignment fields and a nonzero alignment weight.
        When: Compute the rollout loss.
        Expect: A ValueError identifies missing alignment fields.
        Why: A requested objective must not be silently omitted.
        """
        context, targets = sample()
        result = rollout(LatestPlusOne(), context, 2)
        with self.assertRaisesRegex(ValueError, "requires model alignment fields"):
            rollout_loss(result, targets, "mse", alignment_weight=0.2)

    def test_velocity_requires_one_scalar_per_step(self):
        """This test aims to verify that rollout_loss requires one velocity penalty per forecast step.

        Test ID: LO24
        Given: Two prediction steps and only one velocity penalty.
        When: Compute the rollout loss.
        Expect: A ValueError identifies the missing step penalty.
        Why: A shorter penalty sequence must not silently omit regularization.
        """
        prediction = torch.ones(1, 2, 1, 1, 1)
        result = Rollout(prediction, None, torch.zeros(1))
        with self.assertRaisesRegex(ValueError, "one penalty per forecast step"):
            rollout_loss(result, prediction, "mse")
