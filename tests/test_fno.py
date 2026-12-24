"""Check the standard FNO wrapper against neuralop's model."""

from pathlib import Path
import sys
import unittest

import torch
from neuralop.layers.fno_block import FNOBlocks
from neuralop.models import FNO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from operatorbench.models import FNO2d


def matched_models():
    """Construct wrapper and native models with the same seed and settings."""
    options = dict(
        in_channels=2, out_channels=1, hidden_channels=4, n_modes=(4, 4), n_layers=2
    )
    torch.manual_seed(17)
    wrapper = FNO2d(**options)
    torch.manual_seed(17)
    native = FNO(**options)
    return wrapper, native


class FNOConstructionTests(unittest.TestCase):
    def test_uses_native_model(self):
        """This test aims to verify that FNO2d is a neuralop FNO model.

        Test ID: FN01
        Given: A standard FNO wrapper with ten inputs and one output.
        When: Inspect the constructed model.
        Expect: The model is an instance of neuralop.models.FNO.
        Why: The baseline must use the established FNO implementation.
        """
        self.assertIsInstance(FNO2d(in_channels=10, out_channels=1), FNO)

    def test_uses_native_fno_blocks(self):
        """This test aims to verify that FNO2d uses neuralop's FNO blocks.

        Test ID: FN02
        Given: A standard FNO wrapper.
        When: Inspect its model's hidden blocks.
        Expect: They are neuralop FNOBlocks.
        Why: The baseline should retain the backend's block computation.
        """
        self.assertIsInstance(
            FNO2d(in_channels=10, out_channels=1).fno_blocks, FNOBlocks
        )

    def test_defaults_match_requested_width_depth_and_bandwidth(self):
        """This test aims to verify that FNO2d selects the baseline's size and bandwidth.

        Test ID: FN03
        Given: Ten input channels and one output channel without other options.
        When: Inspect the resolved native model.
        Expect: It has width 20, four layers and neuralop modes (24, 22).
        Why: These settings keep the reference width, depth and retained frequency counts.
        """
        model = FNO2d(in_channels=10, out_channels=1)
        self.assertEqual(model.hidden_channels, 20)
        self.assertEqual(model.n_layers, 4)
        self.assertEqual(tuple(model.n_modes), (24, 22))

    def test_leaves_other_native_defaults(self):
        """This test aims to verify that FNO2d retains the native FNO's remaining defaults.

        Test ID: FN04
        Given: A wrapper and an independently constructed native FNO with matching dimensions and seed.
        When: Compare their initialized named parameters.
        Expect: Parameter names and tensor values match exactly.
        Why: Hidden changes to native defaults or initialization would alter the baseline.
        """
        wrapper, native = matched_models()
        actual = dict(wrapper.named_parameters())
        expected = dict(native.named_parameters())
        self.assertEqual(actual.keys(), expected.keys())
        for name in actual:
            with self.subTest(name=name):
                torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)

    def test_channel_and_layer_counts_must_be_integers(self):
        """This test aims to verify that FNO2d rejects noninteger channel and layer counts.

        Test ID: FN05
        Given: Each channel or layer count is True, 2.5, '2' or None.
        When: Construct FNO2d.
        Expect: TypeError identifies the changed count.
        Why: Architecture sizes must not depend on implicit numeric conversion.
        """
        for name in ("in_channels", "out_channels", "hidden_channels", "n_layers"):
            for value in (True, 2.5, "2", None):
                options = dict(
                    in_channels=2, out_channels=1, hidden_channels=4, n_layers=2
                )
                options[name] = value
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaisesRegex(TypeError, name),
                ):
                    FNO2d(**options)

    def test_channel_and_layer_counts_meet_minimum(self):
        """This test aims to verify that FNO2d rejects counts below their minimum.

        Test ID: FN06
        Given: Input channels, output channels or layers equal zero, or hidden width equal one.
        When: Construct FNO2d.
        Expect: ValueError identifies the changed count.
        Why: Native channel MLP defaults need nonempty dimensions and at least two hidden channels.
        """
        for name, value in (
            ("in_channels", 0),
            ("out_channels", 0),
            ("hidden_channels", 1),
            ("n_layers", 0),
        ):
            options = dict(in_channels=2, out_channels=1, hidden_channels=4, n_layers=2)
            options[name] = value
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                FNO2d(**options)

    def test_modes_require_ordered_pair(self):
        """This test aims to verify that FNO2d requires an ordered pair of mode counts.

        Test ID: FN07
        Given: An integer, string, set, empty list, one-item list or three-item list for n_modes.
        When: Construct FNO2d.
        Expect: TypeError or ValueError identifies n_modes.
        Why: Each of the two spatial axes requires one explicit mode count.
        """
        for modes in (2, "2", {2}, [], [2], [2, 2, 2]):
            with (
                self.subTest(modes=modes),
                self.assertRaisesRegex((TypeError, ValueError), "n_modes"),
            ):
                FNO2d(in_channels=1, out_channels=1, n_modes=modes)

    def test_modes_require_positive_integers(self):
        """This test aims to verify that FNO2d rejects invalid individual mode counts.

        Test ID: FN08
        Given: Either mode count set to True, 2.5, zero or minus one.
        When: Construct FNO2d.
        Expect: TypeError or ValueError identifies n_modes.
        Why: Fourier bandwidth must use positive integers rather than coercion.
        """
        for index in (0, 1):
            for value in (True, 2.5, 0, -1):
                modes = [4, 4]
                modes[index] = value
                with (
                    self.subTest(index=index, value=value),
                    self.assertRaisesRegex((TypeError, ValueError), "n_modes"),
                ):
                    FNO2d(in_channels=1, out_channels=1, n_modes=modes)

    def test_mode_list_is_copied(self):
        """This test aims to verify that FNO2d owns its mode declaration.

        Test ID: FN09
        Given: A model constructed with caller-owned list [4, 4].
        When: Change the caller's list to [8, 4].
        Expect: The model still declares modes (4, 4).
        Why: Later edits to a configuration list must not change a constructed model.
        """
        modes = [4, 4]
        model = FNO2d(in_channels=1, out_channels=1, n_modes=modes)
        modes[0] = 8
        self.assertEqual(tuple(model.n_modes), (4, 4))


class FNOBehaviorTests(unittest.TestCase):
    def test_forward_matches_native_model(self):
        """This test aims to verify that FNO2d matches the native model's output.

        Test ID: FN10
        Given: Wrapper and native FNOs with the same seed and two-channel 8x10 inputs.
        When: Evaluate both models.
        Expect: Their outputs are exactly equal.
        Why: The wrapper should preserve the complete native model computation.
        """
        wrapper, native = matched_models()
        x = torch.randn(2, 2, 8, 10, generator=torch.Generator().manual_seed(9))
        torch.testing.assert_close(wrapper(x), native(x), rtol=0, atol=0)

    def test_input_gradient_matches_native_model(self):
        """This test aims to verify that FNO2d matches the native model's input gradients.

        Test ID: FN11
        Given: Matched FNOs and equal differentiable two-channel inputs.
        When: Differentiate each mean squared prediction with respect to its input.
        Expect: Input gradients are exactly equal.
        Why: The wrapper must not change backpropagation through the baseline.
        """
        wrapper, native = matched_models()
        x = torch.randn(
            2, 2, 8, 10, generator=torch.Generator().manual_seed(10)
        ).requires_grad_()
        y = x.detach().clone().requires_grad_()
        (actual,) = torch.autograd.grad(wrapper(x).square().mean(), x)
        (expected,) = torch.autograd.grad(native(y).square().mean(), y)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_parameter_gradients_match_native_model(self):
        """This test aims to verify that FNO2d matches the native model's parameter gradients.

        Test ID: FN12
        Given: Matched FNOs and identical two-channel inputs.
        When: Backpropagate each mean squared prediction.
        Expect: Every matching parameter gradient is exactly equal.
        Why: The baseline's learning signals should remain those of the native model.
        """
        wrapper, native = matched_models()
        x = torch.randn(2, 2, 8, 10, generator=torch.Generator().manual_seed(11))
        wrapper(x).square().mean().backward()
        native(x).square().mean().backward()
        actual = dict(wrapper.named_parameters())
        for name, param in native.named_parameters():
            with self.subTest(name=name):
                torch.testing.assert_close(
                    actual[name].grad, param.grad, rtol=0, atol=0
                )

    def test_optimizer_update_matches_native_model(self):
        """This test aims to verify that FNO2d matches one native Adam update.

        Test ID: FN13
        Given: Matched FNOs, equal inputs and fresh Adam optimizers with learning rate 0.001.
        When: Backpropagate mean squared predictions and step both optimizers.
        Expect: Every matching parameter is exactly equal afterward.
        Why: Equivalent predictions should also yield equivalent training updates.
        """
        wrapper, native = matched_models()
        x = torch.randn(2, 2, 8, 10, generator=torch.Generator().manual_seed(12))
        first = torch.optim.Adam(wrapper.parameters(), lr=0.001)
        second = torch.optim.Adam(native.parameters(), lr=0.001)
        wrapper(x).square().mean().backward()
        native(x).square().mean().backward()
        first.step()
        second.step()
        actual = dict(wrapper.named_parameters())
        for name, param in native.named_parameters():
            with self.subTest(name=name):
                torch.testing.assert_close(actual[name], param, rtol=0, atol=0)

    def test_output_shape(self):
        """This test aims to verify that FNO2d preserves the spatial grid and uses configured output channels.

        Test ID: FN14
        Given: A two-input, three-output model and a batch of four 8x9 fields.
        When: Evaluate the model.
        Expect: Output shape is (4, 3, 8, 9).
        Why: The next-frame predictor must retain spatial positions and requested variable count.
        """
        model = FNO2d(
            in_channels=2, out_channels=3, hidden_channels=4, n_modes=(4, 4), n_layers=2
        )
        self.assertEqual(model(torch.randn(4, 2, 8, 9)).shape, (4, 3, 8, 9))

    def test_checkpoint_round_trip(self):
        """This test aims to verify that FNO2d restores a nested native model's weights.

        Test ID: FN15
        Given: Two independently initialized models with the same architecture.
        When: Load the first wrapper's state dictionary into the second.
        Expect: The restored model produces the same output exactly.
        Why: A trained model must be restorable for later evaluation.
        """
        first = FNO2d(
            in_channels=2, out_channels=1, hidden_channels=4, n_modes=(4, 4), n_layers=2
        )
        second = FNO2d(
            in_channels=2, out_channels=1, hidden_channels=4, n_modes=(4, 4), n_layers=2
        )
        second.load_state_dict(first.state_dict())
        x = torch.randn(2, 2, 8, 10, generator=torch.Generator().manual_seed(13))
        torch.testing.assert_close(first(x), second(x), rtol=0, atol=0)

    def test_nested_checkpoint_round_trip(self):
        """This test aims to verify that FNO2d restores when nested inside another module.

        Test ID: FN22
        Given: Two parent modules containing independently initialized FNO2d models.
        When: Load the first parent's state dictionary into the second.
        Expect: Loading succeeds and both parents produce the same output.
        Why: Training checkpoints need ordinary prefixed PyTorch model state.
        """
        options = dict(
            in_channels=2, out_channels=1, hidden_channels=4, n_modes=(4, 4), n_layers=2
        )
        first = torch.nn.Sequential(FNO2d(**options))
        second = torch.nn.Sequential(FNO2d(**options))
        second.load_state_dict(first.state_dict())
        x = torch.randn(2, 2, 8, 10, generator=torch.Generator().manual_seed(14))
        torch.testing.assert_close(first(x), second(x), rtol=0, atol=0)

    def test_model_can_fit_small_fixed_batch(self):
        """This test aims to verify that FNO2d can reduce error on a simple fixed training batch.

        Test ID: FN23
        Given: Four seeded 8x8 fields and targets equal to half the field plus 0.25.
        When: Train a small FNO for 80 Adam updates at learning rate 0.01.
        Expect: Mean squared error falls below one tenth of its initial value.
        Why: A real optimization check can reveal failures that forward parity alone misses.
        """
        torch.manual_seed(33)
        model = FNO2d(
            in_channels=1, out_channels=1, hidden_channels=4, n_modes=(4, 4), n_layers=2
        )
        x = torch.randn(4, 1, 8, 8)
        target = 0.5 * x + 0.25
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        initial = (model(x) - target).square().mean().item()
        for _ in range(80):
            optimizer.zero_grad()
            loss = (model(x) - target).square().mean()
            loss.backward()
            optimizer.step()
        final = (model(x) - target).square().mean().item()
        self.assertLess(final, initial / 10)

    def test_cuda_matches_native_model(self):
        """This test aims to verify that FNO2d matches neuralop's model on CUDA.

        Test ID: FN16
        Given: Matched wrapper and native models and the same CUDA input.
        When: Evaluate both models on CUDA.
        Expect: Their output tensors agree exactly.
        Why: The intended GPU environment requires device-specific verification.
        """
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        wrapper, native = matched_models()
        x = torch.randn(2, 2, 8, 10, device="cuda")
        torch.testing.assert_close(wrapper.cuda()(x), native.cuda()(x), rtol=0, atol=0)


class FNOInputTests(unittest.TestCase):
    def test_rejects_non_tensor(self):
        """This test aims to verify that FNO2d rejects non-tensor input.

        Test ID: FN17
        Given: A Python list passed to FNO2d.
        When: Evaluate the model.
        Expect: TypeError requires a torch.Tensor.
        Why: Implicit conversion would hide input dtype and device.
        """
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            FNO2d(in_channels=1, out_channels=1)([1])

    def test_rejects_wrong_rank_or_empty_axes(self):
        """This test aims to verify that FNO2d requires four nonempty axes.

        Test ID: FN18
        Given: A three-dimensional tensor or an empty batch.
        When: Evaluate the model.
        Expect: ValueError identifies the nonempty four-axis contract.
        Why: Batch, channel and two spatial axes must be explicit.
        """
        model = FNO2d(in_channels=1, out_channels=1)
        for x in (torch.ones(1, 8, 8), torch.ones(0, 1, 8, 8)):
            with (
                self.subTest(shape=x.shape),
                self.assertRaisesRegex(ValueError, "nonempty axes"),
            ):
                model(x)

    def test_rejects_unsupported_dtype(self):
        """This test aims to verify that FNO2d accepts only float32 inputs.

        Test ID: FN19
        Given: Float64, float16 or integer inputs.
        When: Evaluate the model.
        Expect: TypeError requires float32.
        Why: The pinned model's Fourier path uses complex64 parameters.
        """
        model = FNO2d(in_channels=1, out_channels=1)
        for dtype in (torch.float64, torch.float16, torch.int64):
            with (
                self.subTest(dtype=dtype),
                self.assertRaisesRegex(TypeError, "float32"),
            ):
                model(torch.ones(1, 1, 8, 8, dtype=dtype))

    def test_rejects_wrong_channel_count(self):
        """This test aims to verify that FNO2d rejects an incorrect number of input channels.

        Test ID: FN20
        Given: A model configured for two input channels and a one-channel input.
        When: Evaluate the model.
        Expect: ValueError requires two channels.
        Why: History and variable channels must match the model's lifting layer.
        """
        with self.assertRaisesRegex(ValueError, "2 channels"):
            FNO2d(in_channels=2, out_channels=1)(torch.ones(1, 1, 8, 8))

    def test_rejects_odd_height(self):
        """This test aims to verify that FNO2d rejects an odd grid height.

        Test ID: FN21
        Given: A float32 input on a 9x8 grid.
        When: Evaluate the model.
        Expect: ValueError requires even height.
        Why: The pinned backend uses an incorrect inverse frequency shift for odd heights.
        """
        with self.assertRaisesRegex(ValueError, "height must be even"):
            FNO2d(in_channels=1, out_channels=1)(torch.ones(1, 1, 9, 8))


if __name__ == "__main__":
    unittest.main()
