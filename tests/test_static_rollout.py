"""Check fixed spatial conditioning in autoregressive training and evaluation."""

import unittest
from unittest.mock import Mock

import torch
from torch import nn

from operatorbench.training.losses import rollout_loss
from operatorbench.training.rollout import rollout
from operatorbench.training.rollout_training import RolloutTraining


class ConditionedModel(nn.Module):
    """Scale the latest dynamic channel and add the last static channel."""

    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(weight))
        self.inputs = []

    def forward(self, inputs):
        self.inputs.append(inputs.detach().clone())
        return self.weight * inputs[:, -2:-1] + inputs[:, -1:]


def scalar_batch():
    """Return two dynamic histories, two targets and one fixed condition."""
    context = torch.tensor([4.0, 6.0]).reshape(1, 2, 1, 1, 1)
    targets = torch.tensor([16.0, 26.0]).reshape(1, 2, 1, 1, 1)
    static = torch.tensor([5.0]).reshape(1, 1, 1, 1)
    return context, targets, static


class StaticRolloutTests(unittest.TestCase):
    def test_static_channels_follow_flattened_dynamic_history(self):
        """This test aims to verify that rollout appends static channels once per step.

        Test ID: SR01
        Given: Two two-channel histories [1, 10], [2, 20] and static value 3.
        When: Predict two frames by adding the static value to both latest channels.
        Expect: Inputs are [1,10,2,20,3], then [2,20,5,23,3]; outputs have two channels.
        Why: Geometry conditions every step without becoming history or a prediction.
        """
        seen = []

        def model(inputs):
            seen.append(inputs.clone())
            return inputs[:, 2:4] + inputs[:, 4:5]

        context = torch.tensor([1.0, 10.0, 2.0, 20.0]).reshape(1, 2, 1, 1, 2)
        static = torch.full((1, 1, 1, 1), 3.0)
        result = rollout(model, context, 2, static_fields=static)
        expected_inputs = ([1.0, 10.0, 2.0, 20.0, 3.0], [2.0, 20.0, 5.0, 23.0, 3.0])
        for actual, expected in zip(seen, expected_inputs):
            torch.testing.assert_close(actual.flatten(), torch.tensor(expected))
        expected = torch.tensor([5.0, 23.0, 8.0, 26.0]).reshape(1, 2, 1, 1, 2)
        torch.testing.assert_close(result.predictions, expected)

    def test_rollout_preserves_caller_static_values(self):
        """This test aims to verify that rollout does not modify caller conditioning.

        Test ID: SR02
        Given: Spatial static values [-2, 5] and two dynamic history frames.
        When: Forecast three steps with a conditioned model.
        Expect: The caller's static tensor retains exactly [-2, 5].
        Why: Reusing geometry across rollouts must not mutate source data.
        """
        context = torch.ones(1, 2, 1, 2, 1)
        static = torch.tensor([-2.0, 5.0]).reshape(1, 1, 2, 1)
        original = static.clone()
        rollout(ConditionedModel(), context, 3, static_fields=static)
        torch.testing.assert_close(static, original, rtol=0, atol=0)

    def test_static_rollout_gradients_match_recurrence_with_checkpointing(self):
        """This test aims to verify that rollout differentiates fixed conditioning across steps.

        Test ID: SR03
        Given: y_next = 2*y + 5, latest y=3, and two forecast steps.
        When: Differentiate the prediction sum with and without checkpointed steps.
        Expect: Outputs [11,27], weight gradient 20, latest gradient 6, static gradient 4.
        Why: Appending geometry must preserve feedback and recomputation gradients.
        """
        for checkpoint_steps in (False, True):
            with self.subTest(checkpoint_steps=checkpoint_steps):
                model = ConditionedModel(2.0)
                context = (
                    torch.tensor([1.0, 3.0]).reshape(1, 2, 1, 1, 1).requires_grad_()
                )
                static = torch.full((1, 1, 1, 1), 5.0, requires_grad=True)
                result = rollout(
                    model,
                    context,
                    2,
                    static_fields=static,
                    checkpoint_steps=checkpoint_steps,
                )
                result.predictions.sum().backward()
                torch.testing.assert_close(
                    result.predictions.flatten(), torch.tensor([11.0, 27.0])
                )
                torch.testing.assert_close(model.weight.grad, torch.tensor(20.0))
                torch.testing.assert_close(
                    context.grad.flatten(), torch.tensor([0.0, 6.0])
                )
                torch.testing.assert_close(static.grad, torch.full_like(static, 4.0))

    def test_static_fields_must_be_tensors(self):
        """This test aims to verify that rollout rejects non-tensor static fields.

        Test ID: SR04
        Given: A nested Python list supplied as spatial conditioning.
        When: Forecast a frame.
        Expect: TypeError names static_fields and the torch.Tensor requirement.
        Why: Implicit conversion could silently choose a different device or precision.
        """
        with self.assertRaisesRegex(TypeError, "static_fields must be a torch.Tensor"):
            rollout(
                ConditionedModel(),
                torch.ones(1, 2, 1, 1, 1),
                1,
                static_fields=[[[[1.0]]]],
            )

    def test_static_fields_require_four_nonempty_axes(self):
        """This test aims to verify that rollout rejects malformed static tensor ranks.

        Test ID: SR05
        Given: A three-axis static tensor or a four-axis tensor with no channels.
        When: Forecast a frame.
        Expect: ValueError requires four nonempty axes.
        Why: Static fields have one batch axis, two spatial axes and a channel axis.
        """
        for shape in ((1, 1, 1), (1, 1, 1, 0)):
            with (
                self.subTest(shape=shape),
                self.assertRaisesRegex(ValueError, "four|4 nonempty axes"),
            ):
                rollout(
                    ConditionedModel(),
                    torch.ones(1, 2, 1, 1, 1),
                    1,
                    static_fields=torch.ones(shape),
                )

    def test_static_fields_match_batch_and_space(self):
        """This test aims to verify that rollout rejects static batch or spatial mismatch.

        Test ID: SR06
        Given: Static fields with a different batch, height or width from context.
        When: Forecast a frame.
        Expect: ValueError names the context batch, height and width requirement.
        Why: Broadcasting must not reuse another sample's geometry.
        """
        for shape in ((2, 1, 1, 1), (1, 2, 1, 1), (1, 1, 2, 1)):
            with (
                self.subTest(shape=shape),
                self.assertRaisesRegex(ValueError, "context batch, height and width"),
            ):
                rollout(
                    ConditionedModel(),
                    torch.ones(1, 2, 1, 1, 1),
                    1,
                    static_fields=torch.ones(shape),
                )

    def test_static_fields_require_floating_values(self):
        """This test aims to verify that rollout rejects nonfloating static tensors.

        Test ID: SR07
        Given: Integer spatial conditioning and floating-point context.
        When: Forecast a frame.
        Expect: TypeError requires float32 or float64 for static_fields.
        Why: The data adapter owns explicit conversion of native masks to model inputs.
        """
        with self.assertRaisesRegex(
            TypeError, "static_fields must have float32 or float64 dtype"
        ):
            rollout(
                ConditionedModel(),
                torch.ones(1, 2, 1, 1, 1),
                1,
                static_fields=torch.ones(1, 1, 1, 1, dtype=torch.int64),
            )

    def test_static_fields_match_context_dtype(self):
        """This test aims to verify that rollout rejects a static precision mismatch.

        Test ID: SR08
        Given: Float64 conditioning and float32 context.
        When: Forecast a frame.
        Expect: ValueError requires the context dtype and device.
        Why: Implicit promotion can conflict with model parameters and alter runtime cost.
        """
        with self.assertRaisesRegex(ValueError, "context dtype and device"):
            rollout(
                ConditionedModel(),
                torch.ones(1, 2, 1, 1, 1),
                1,
                static_fields=torch.ones(1, 1, 1, 1, dtype=torch.float64),
            )

    def test_static_fields_match_context_device(self):
        """This test aims to verify that rollout rejects a static device mismatch.

        Test ID: SR09
        Given: CPU context and shape-only static fields on the meta device.
        When: Forecast a frame.
        Expect: ValueError requires the context dtype and device before accessing values.
        Why: A device contract error should not reach concatenation or model execution.
        """
        with self.assertRaisesRegex(ValueError, "context dtype and device"):
            rollout(
                ConditionedModel(),
                torch.ones(1, 2, 1, 1, 1),
                1,
                static_fields=torch.ones(1, 1, 1, 1, device="meta"),
            )

    def test_static_fields_require_finite_values(self):
        """This test aims to verify that rollout rejects nonfinite static conditioning.

        Test ID: SR10
        Given: Static conditioning containing NaN, positive infinity or negative infinity.
        When: Forecast a frame.
        Expect: ValueError identifies nonfinite static_fields before the model runs.
        Why: Data policy must resolve source values before autoregressive evaluation.
        """
        model = Mock()
        for value in (float("nan"), float("inf"), -float("inf")):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(
                    ValueError, "static_fields must contain finite values"
                ),
            ):
                rollout(
                    model,
                    torch.ones(1, 2, 1, 1, 1),
                    1,
                    static_fields=torch.full((1, 1, 1, 1), value),
                )
        model.assert_not_called()

    def test_static_mask_does_not_change_full_grid_loss(self):
        """This test aims to verify that rollout losses include every spatial position.

        Test ID: SR11
        Given: Predictions [2,3], targets [1,1] and static mask [0,1].
        When: Forecast using the mask as conditioning and evaluate MSE.
        Expect: The full-grid loss is (1+4)/2 = 2.5.
        Why: Baseline conditioning does not mask residuals or clamp predicted outputs.
        """
        context = torch.full((1, 1, 1, 2, 1), 2.0)
        static = torch.tensor([0.0, 1.0]).reshape(1, 1, 2, 1)
        result = rollout(ConditionedModel(), context, 1, static_fields=static)
        loss = rollout_loss(result, torch.ones_like(context), "mse").total
        torch.testing.assert_close(loss, torch.tensor(2.5))


class StaticTrainingTests(unittest.TestCase):
    def test_training_normalizes_only_dynamic_fields(self):
        """This test aims to verify that RolloutTraining scales dynamic fields only.

        Test ID: SR12
        Given: Histories [4,6], targets [16,26], saved dynamic scale 2 and static 5.
        When: Train a model adding the static value to the latest normalized prediction.
        Expect: Inputs begin [2,3,5], predictions are [8,13] and MSE is zero.
        Why: Geometry has separate meaning from physical channels and must retain its scale.
        """
        model = ConditionedModel()
        module = RolloutTraining(
            model, loss="mse", normalization_scale=torch.tensor([2.0])
        )
        module.log = Mock()
        context, targets, static = scalar_batch()
        actual = module.training_step((context, targets, static), 0)
        torch.testing.assert_close(actual, torch.tensor(0.0))
        torch.testing.assert_close(
            model.inputs[0].flatten(), torch.tensor([2.0, 3.0, 5.0])
        )
        torch.testing.assert_close(module.normalization_scale, torch.tensor([2.0]))
        torch.testing.assert_close(context.flatten(), torch.tensor([4.0, 6.0]))
        torch.testing.assert_close(targets.flatten(), torch.tensor([16.0, 26.0]))
        torch.testing.assert_close(static.flatten(), torch.tensor([5.0]))

    def test_evaluation_preserves_static_fields_and_physical_unit_metric(self):
        """This test aims to verify that validation and test use unscaled conditioning.

        Test ID: SR13
        Given: Histories [4,6], targets [8,13], saved scale 2 and static 5.
        When: Validate or test a model adding static 5 at each normalized forecast step.
        Expect: Predictions in physical units are [16,26], giving relative L2 exactly 1.
        Why: Held-out evaluation must reuse train scales without scaling geometry or refitting.
        """
        for role in ("val", "test"):
            with self.subTest(role=role):
                model = ConditionedModel()
                module = RolloutTraining(
                    model, loss="mse", normalization_scale=torch.tensor([2.0])
                )
                module.log_dict = Mock()
                context, targets, static = scalar_batch()
                batch = (context, targets / 2, static)
                if role == "val":
                    module.on_validation_epoch_start()
                    module.validation_step(batch, 0)
                    module.on_validation_epoch_end()
                else:
                    module.on_test_epoch_start()
                    module.test_step(batch, 0)
                    module.on_test_epoch_end()
                logged = module.log_dict.call_args.args[0]
                torch.testing.assert_close(
                    logged[f"{role}/relative_l2_full"], torch.tensor(1.0, dtype=torch.float64)
                )
                torch.testing.assert_close(
                    logged[f"{role}/task_per_step"], torch.tensor(29.125, dtype=torch.float64)
                )
                torch.testing.assert_close(
                    model.inputs[0].flatten(), torch.tensor([2.0, 3.0, 5.0])
                )
                torch.testing.assert_close(
                    module.normalization_scale, torch.tensor([2.0])
                )

    def test_training_accepts_static_fields_without_normalization(self):
        """This test aims to verify that RolloutTraining conditions unnormalized batches.

        Test ID: SR14
        Given: Histories [4,6], static 5 and targets [11,16], with scaling disabled.
        When: Train a model adding static 5 at each step.
        Expect: The unchanged inputs produce zero loss.
        Why: Static conditioning must not depend on a particular normalization setting.
        """
        module = RolloutTraining(ConditionedModel(), loss="mse")
        module.log = Mock()
        context, _, static = scalar_batch()
        targets = torch.tensor([11.0, 16.0]).reshape(1, 2, 1, 1, 1)
        actual = module.training_step((context, targets, static), 0)
        torch.testing.assert_close(actual, torch.tensor(0.0))

    def test_training_rejects_invalid_batch_length(self):
        """This test aims to verify that RolloutTraining rejects ambiguous batch arity.

        Test ID: SR15
        Given: A batch containing one or four tensors.
        When: Train one step.
        Expect: ValueError requires context, targets and optional static_fields.
        Why: An extra field must not be ignored or mistaken for model conditioning.
        """
        module = RolloutTraining(ConditionedModel(), loss="mse")
        for count in (1, 4):
            with (
                self.subTest(count=count),
                self.assertRaisesRegex(ValueError, "batch must contain"),
            ):
                module.training_step((torch.ones(1),) * count, 0)


if __name__ == "__main__":
    unittest.main()
