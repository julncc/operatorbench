"""Check the FNO architecture with shearlet spectral convolutions."""

from copy import deepcopy
from pathlib import Path
import socket
import sys
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from neuralop.layers.fno_block import FNOBlocks

try:
    import lightning as L
except ImportError:
    L = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from operatorbench.layers import ShearletConv2d
from operatorbench.models import FNO2d, SNO


def matching_skeletons(grid_size=8):
    """Copy FNO's non-spectral weights to an SNO with the same architecture."""
    fno = FNO2d(in_channels=6, out_channels=2, hidden_channels=4, n_layers=2)
    sno = SNO(3, 2, grid_size, hidden_channels=4, n_layers=2)
    fno_parameters = dict(fno.named_parameters())
    with torch.no_grad():
        for name, weight in sno.named_parameters():
            if not name.startswith("fno_blocks.convs."):
                weight.copy_(fno_parameters[name])
    return fno, sno


if L is not None:

    class LightningSNO(L.LightningModule):
        """Train SNO on two workers to check synchronization."""

        def __init__(self):
            super().__init__()
            self.model = SNO(2, 1, 8, hidden_channels=4, n_layers=1)
            self.register_buffer(
                "initial", self.model.fno_blocks.convs[0].weight.detach().clone()
            )

        def training_step(self, batch, batch_idx):
            history, target = batch
            return (self.model(history) - target).square().mean()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

        def on_train_end(self):
            weights = self.all_gather(self.model.fno_blocks.convs[0].weight.detach())
            torch.testing.assert_close(weights[0], weights[1])
            if torch.equal(weights[0], self.initial):
                raise AssertionError("the shearlet weights did not update")


class SNOTests(unittest.TestCase):
    def test_internal_mode_shape_follows_grid_size(self):
        """This test aims to verify that SNO derives neuralop's mode shape from its grid.

        Test ID: SM00
        Given: An SNO configured for a 16 by 16 grid.
        When: Inspect its neuralop mode shape.
        Expect: Both dimensions are 16.
        Why: The required FNO placeholder must not contain an unrelated fixed mode count.
        """
        model = SNO(2, 1, 16, hidden_channels=4, n_layers=1)
        self.assertEqual(tuple(model.n_modes), (16, 16))

    def test_uses_neuralop_fno_blocks(self):
        """This test aims to verify that SNO uses neuralop's FNO blocks.

        Test ID: SM01
        Given: A two-layer SNO.
        When: Inspect its block stack.
        Expect: The stack is an FNOBlocks instance with two layers.
        Why: SNO and FNO must share the same surrounding operator blocks.
        """
        model = SNO(2, 1, 8, hidden_channels=4, n_layers=2)
        self.assertIsInstance(model.fno_blocks, FNOBlocks)
        self.assertEqual(model.fno_blocks.n_layers, 2)

    def test_blocks_use_shearlet_convolutions(self):
        """This test aims to verify that SNO supplies shearlet convolutions to its FNO blocks.

        Test ID: SM02
        Given: A two-layer SNO.
        When: Inspect each block's spectral convolution.
        Expect: Both are ShearletConv2d instances.
        Why: The spectral layer is the intended distinction from the Fourier baseline.
        """
        model = SNO(2, 1, 8, hidden_channels=4, n_layers=2)
        self.assertEqual(len(model.fno_blocks.convs), 2)
        for conv in model.fno_blocks.convs:
            self.assertIsInstance(conv, ShearletConv2d)

    def test_non_spectral_modules_match_fno(self):
        """This test aims to verify that SNO and FNO have matching non-spectral modules.

        Test ID: SM03
        Given: SNO and FNO with six input channels, two outputs, width four and two layers.
        When: Compare all module paths and types outside the spectral convolutions.
        Expect: Both sets of paths and module types match.
        Why: Lifting, coordinates, skips, channel MLPs and projection must be shared architecture.
        """
        fno, sno = matching_skeletons()

        def modules(model):
            return {
                name: type(module)
                for name, module in model.named_modules()
                if name and not name.startswith("fno_blocks.convs")
            }

        self.assertEqual(modules(sno), modules(fno))

    def test_non_spectral_weights_have_matching_shapes(self):
        """This test aims to verify that SNO and FNO have matching non-spectral parameters.

        Test ID: SM04
        Given: SNO and FNO with the same input, output, width and depth.
        When: Compare non-spectral parameter names and shapes.
        Expect: All such names and shapes match exactly.
        Why: A controlled comparison must not change the surrounding learnable layers.
        """
        fno, sno = matching_skeletons()

        def shapes(model):
            return {
                name: parameter.shape
                for name, parameter in model.named_parameters()
                if not name.startswith("fno_blocks.convs.")
            }

        self.assertEqual(shapes(sno), shapes(fno))

    def test_zero_spectral_paths_match_fno_prediction(self):
        """This test aims to verify that SNO and FNO compute the same non-spectral path.

        Test ID: SM05
        Given: Matching non-spectral weights and zeroed spectral paths in both models.
        When: Predict from the same six-channel input.
        Expect: Predictions agree within float32 tolerance.
        Why: Removing the spectral contributions should leave identical model computations.
        """
        fno, sno = matching_skeletons()
        with torch.no_grad():
            for conv in fno.fno_blocks.convs:
                conv.weight.tensor.zero_()
                if conv.bias is not None:
                    conv.bias.zero_()
            for conv in sno.fno_blocks.convs:
                conv.weight.zero_()
        history = torch.randn(2, 6, 8, 8)
        torch.testing.assert_close(sno(history), fno(history), rtol=1e-6, atol=1e-6)

    def test_output_has_one_channel_per_field_component(self):
        """This test aims to verify that SNO predicts one channel per field component.

        Test ID: SM06
        Given: Three history frames with two channels per frame on an 8x8 grid.
        When: Predict the next frame.
        Expect: The result is a tensor shaped (batch, 2, 8, 8).
        Why: SNO must use the same one-frame prediction contract as FNO.
        """
        model = SNO(
            history=3, channels_per_frame=2, grid_size=8, hidden_channels=4, n_layers=2
        )
        output = model(torch.randn(2, 6, 8, 8))
        self.assertIsInstance(output, torch.Tensor)
        self.assertEqual(output.shape, (2, 2, 8, 8))

    def test_no_latest_frame_residual(self):
        """This test aims to verify that SNO has no latest-frame output residual.

        Test ID: SM07
        Given: An SNO with all parameters set to zero and a nonzero history.
        When: Predict the next frame.
        Expect: The prediction is zero everywhere.
        Why: The baseline should not add the latest input frame to its output.
        """
        model = SNO(2, 1, 8, hidden_channels=4, n_layers=2)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        output = model(torch.ones(1, 2, 8, 8))
        torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)

    def test_shearlet_weights_affect_predictions(self):
        """This test aims to verify that the shearlet convolution affects SNO predictions.

        Test ID: SM08
        Given: A model and a copy with both shearlet weight tensors set to zero.
        When: Predict from the same random input.
        Expect: Their predictions differ.
        Why: The model must actually use its learned shearlet spectral paths.
        """
        torch.manual_seed(401)
        model = SNO(2, 1, 8, hidden_channels=4, n_layers=2)
        without_spectral = deepcopy(model)
        with torch.no_grad():
            for conv in without_spectral.fno_blocks.convs:
                conv.weight.zero_()
        history = torch.randn(1, 2, 8, 8)
        self.assertGreater(
            (model(history) - without_spectral(history)).abs().max().item(), 1e-7
        )

    def test_shearlet_weights_receive_gradients(self):
        """This test aims to verify that SNO backpropagates into the shearlet weights.

        Test ID: SM09
        Given: A model and a random history.
        When: Backpropagate the squared prediction mean.
        Expect: The first shearlet weight gradient is finite and nonzero.
        Why: The substituted spectral layer must be trainable.
        """
        torch.manual_seed(402)
        model = SNO(2, 1, 8, hidden_channels=4, n_layers=2)
        model(torch.randn(2, 2, 8, 8)).square().mean().backward()
        gradient = model.fno_blocks.convs[0].weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().max().item(), 0)

    def test_fixed_batch_loss_decreases(self):
        """This test aims to verify that SNO can reduce prediction loss on a fixed batch.

        Test ID: SM10
        Given: Two fixed 8x8 histories and targets shifted by one pixel.
        When: Optimize the model for 20 Adam steps on that batch.
        Expect: Mean squared prediction error decreases.
        Why: The complete model needs a basic learning sanity check.
        """
        torch.manual_seed(403)
        model = SNO(2, 1, 8, hidden_channels=4, n_layers=2)
        history = torch.randn(2, 2, 8, 8)
        target = torch.roll(history[:, -1:], 1, -1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        initial = (model(history) - target).square().mean().item()
        for _ in range(20):
            optimizer.zero_grad()
            error = (model(history) - target).square().mean()
            error.backward()
            optimizer.step()
        self.assertLess((model(history) - target).square().mean().item(), initial)

    def test_training_grid_defaults_to_grid_size(self):
        """This test aims to verify that SNO defaults train_grid_size to grid_size.

        Test ID: SM11
        Given: An 8x8 model without an explicit training grid.
        When: Construct the model.
        Expect: Its training grid is 8.
        Why: Training and inference on the same grid need only one grid setting.
        """
        self.assertEqual(SNO(1, 1, 8, hidden_channels=4, n_layers=1).train_grid_size, 8)

    def test_checkpoint_round_trip_preserves_prediction(self):
        """This test aims to verify that an SNO checkpoint restores its prediction.

        Test ID: SM12
        Given: Two SNO models with identical configuration and one 8x8 input.
        When: Load the first model's state into the second.
        Expect: Their predictions match exactly on CPU.
        Why: Saved model weights must reproduce later evaluations.
        """
        first = SNO(2, 1, 8, hidden_channels=4, n_layers=2)
        second = SNO(2, 1, 8, hidden_channels=4, n_layers=2)
        second.load_state_dict(first.state_dict())
        history = torch.randn(1, 2, 8, 8)
        torch.testing.assert_close(first(history), second(history), rtol=0, atol=0)

    def test_checkpoint_works_when_nested_in_module(self):
        """This test aims to verify that a nested SNO can restore its state.

        Test ID: SM13
        Given: Two sequential modules containing identically configured SNO models.
        When: Load the first module's state into the second.
        Expect: Loading succeeds without missing or unexpected state keys.
        Why: Lightning and other training modules nest the model.
        """
        first = nn.Sequential(SNO(1, 1, 8, hidden_channels=4, n_layers=1))
        second = nn.Sequential(SNO(1, 1, 8, hidden_channels=4, n_layers=1))
        result = second.load_state_dict(first.state_dict())
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])

    def test_weights_transfer_to_finer_grid(self):
        """This test aims to verify that SNO weights can be applied to a finer grid.

        Test ID: SM14
        Given: An 8x8 trained-grid model and a 16x16 evaluation model referencing the 8x8 grid.
        When: Load the weights and predict on a 16x16 input.
        Expect: The prediction is finite with the expected 16x16 shape.
        Why: Resolution transfer must rebuild the shearlet basis for the evaluation grid.
        """
        trained = SNO(2, 1, 8, hidden_channels=4, n_layers=2)
        fine = SNO(2, 1, 16, train_grid_size=8, hidden_channels=4, n_layers=2)
        fine.load_state_dict(trained.state_dict())
        prediction = fine(torch.randn(1, 2, 16, 16))
        self.assertEqual(prediction.shape, (1, 1, 16, 16))
        self.assertTrue(torch.isfinite(prediction).all())

    def test_checkpoint_rejects_different_training_grid(self):
        """This test aims to verify that SNO rejects weights from another training grid.

        Test ID: SM15
        Given: Two models on the same current grid but with training grids 8 and 16.
        When: Load one's weights into the other.
        Expect: RuntimeError identifies incompatible shearlet construction settings.
        Why: Identical learned weight shapes do not make different frequency bases interchangeable.
        """
        first = SNO(1, 1, 16, train_grid_size=16, hidden_channels=4, n_layers=1)
        other = SNO(1, 1, 16, train_grid_size=8, hidden_channels=4, n_layers=1)
        with self.assertRaisesRegex(RuntimeError, "reference_size and shears"):
            other.load_state_dict(first.state_dict())

    def test_grid_size_must_be_even(self):
        """This test aims to verify that SNO rejects an odd current-grid size.

        Test ID: SM16
        Given: A grid size of nine.
        When: Construct the model.
        Expect: ValueError requires an even grid.
        Why: The SNO baseline follows the same spatial contract as FNO2d.
        """
        with self.assertRaisesRegex(ValueError, "grid_size must be even"):
            SNO(1, 1, 9)

    def test_grid_size_requires_integer(self):
        """This test aims to verify that SNO rejects noninteger current-grid sizes.

        Test ID: SM17
        Given: A current grid size of True or 8.0.
        When: Construct the model with each value.
        Expect: TypeError identifies grid_size.
        Why: The current grid must have an explicit integer size.
        """
        for grid in (True, 8.0):
            with (
                self.subTest(grid=grid),
                self.assertRaisesRegex(TypeError, "grid_size"),
            ):
                SNO(1, 1, grid)

    def test_grid_size_has_minimum(self):
        """This test aims to verify that SNO rejects a current-grid size below two.

        Test ID: SM18
        Given: A current grid size of one.
        When: Construct the model.
        Expect: ValueError identifies grid_size.
        Why: The frequency grid must contain at least two points per axis.
        """
        with self.assertRaisesRegex(ValueError, "grid_size"):
            SNO(1, 1, 1)

    def test_training_grid_size_requires_integer(self):
        """This test aims to verify that SNO rejects noninteger training-grid sizes.

        Test ID: SM19
        Given: A training grid size of True or 8.0.
        When: Construct the model with each value.
        Expect: TypeError identifies train_grid_size.
        Why: The grid defining the shearlet basis must have an explicit integer size.
        """
        for grid in (True, 8.0):
            with (
                self.subTest(grid=grid),
                self.assertRaisesRegex(TypeError, "train_grid_size"),
            ):
                SNO(1, 1, 8, train_grid_size=grid)

    def test_training_grid_size_has_minimum(self):
        """This test aims to verify that SNO rejects a training-grid size below two.

        Test ID: SM20
        Given: A training grid size of one.
        When: Construct the model.
        Expect: ValueError identifies train_grid_size.
        Why: The reference frequency grid must contain at least two points per axis.
        """
        with self.assertRaisesRegex(ValueError, "train_grid_size"):
            SNO(1, 1, 8, train_grid_size=1)

    def test_nonpositive_history_is_rejected(self):
        """This test aims to verify that SNO rejects a nonpositive history length.

        Test ID: SM21
        Given: A history length of zero.
        When: Construct the model.
        Expect: ValueError identifies history.
        Why: Prediction requires at least one input frame.
        """
        with self.assertRaisesRegex(ValueError, "history"):
            SNO(0, 1, 8)

    def test_history_requires_integer(self):
        """This test aims to verify that SNO rejects a noninteger history length.

        Test ID: SM22
        Given: A boolean history length.
        When: Construct the model.
        Expect: TypeError identifies history.
        Why: A frame count must be an explicit integer.
        """
        with self.assertRaisesRegex(TypeError, "history"):
            SNO(True, 1, 8)

    def test_nonpositive_field_channels_are_rejected(self):
        """This test aims to verify that SNO rejects a nonpositive field-channel count.

        Test ID: SM23
        Given: Zero channels per frame.
        When: Construct the model.
        Expect: ValueError identifies channels_per_frame.
        Why: Each frame must contain at least one field component.
        """
        with self.assertRaisesRegex(ValueError, "channels_per_frame"):
            SNO(1, 0, 8)

    def test_field_channels_require_integer(self):
        """This test aims to verify that SNO rejects a noninteger field-channel count.

        Test ID: SM24
        Given: A boolean field-channel count.
        When: Construct the model.
        Expect: TypeError identifies channels_per_frame.
        Why: A field-channel count must be an explicit integer.
        """
        with self.assertRaisesRegex(TypeError, "channels_per_frame"):
            SNO(1, True, 8)

    def test_hidden_channels_match_fno_minimum(self):
        """This test aims to verify that SNO enforces the FNO baseline's minimum width.

        Test ID: SM25
        Given: A hidden width of one.
        When: Construct the model.
        Expect: ValueError identifies hidden_channels.
        Why: The shared channel MLP must have a nonempty hidden layer.
        """
        with self.assertRaisesRegex(ValueError, "hidden_channels"):
            SNO(1, 1, 8, hidden_channels=1)

    def test_layer_count_must_be_positive(self):
        """This test aims to verify that SNO rejects a nonpositive layer count.

        Test ID: SM26
        Given: Zero operator layers.
        When: Construct the model.
        Expect: ValueError identifies n_layers.
        Why: The model requires at least one spectral block.
        """
        with self.assertRaisesRegex(ValueError, "n_layers"):
            SNO(1, 1, 8, n_layers=0)

    def test_wrong_channel_count_is_rejected(self):
        """This test aims to verify that SNO rejects a history with the wrong number of channels.

        Test ID: SM27
        Given: A model expecting three frames with two channels and an input with five channels.
        When: Predict a frame.
        Expect: ValueError reports that six input channels are required.
        Why: Time and field channels must be packed consistently.
        """
        model = SNO(3, 2, 8, hidden_channels=4, n_layers=1)
        with self.assertRaisesRegex(ValueError, "6 channels"):
            model(torch.randn(1, 5, 8, 8))

    def test_wrong_grid_is_rejected(self):
        """This test aims to verify that SNO rejects a history from the wrong spatial grid.

        Test ID: SM28
        Given: An 8x8 model and a 10x10 history.
        When: Predict a frame.
        Expect: ValueError reports the required 8x8 grid.
        Why: The shearlet basis is built for the model's grid.
        """
        model = SNO(1, 1, 8, hidden_channels=4, n_layers=1)
        with self.assertRaisesRegex(ValueError, "spatial shape"):
            model(torch.randn(1, 1, 10, 10))

    def test_wrong_dtype_is_rejected(self):
        """This test aims to verify that SNO rejects a history with an unsupported dtype.

        Test ID: SM29
        Given: An 8x8 model and a float64 history.
        When: Predict a frame.
        Expect: TypeError requires float32.
        Why: The shared FNO baseline and shearlet weights use float32.
        """
        model = SNO(1, 1, 8, hidden_channels=4, n_layers=1)
        with self.assertRaisesRegex(TypeError, "float32"):
            model(torch.randn(1, 1, 8, 8, dtype=torch.float64))

    def test_nontensor_history_is_rejected(self):
        """This test aims to verify that SNO rejects a history that is not a tensor.

        Test ID: SM30
        Given: A Python list instead of a history tensor.
        When: Predict a frame.
        Expect: TypeError requests a torch.Tensor.
        Why: The model must not silently choose a tensor dtype or device.
        """
        model = SNO(1, 1, 8, hidden_channels=4, n_layers=1)
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            model([[1]])

    def test_empty_batch_is_rejected(self):
        """This test aims to verify that SNO rejects an empty history batch.

        Test ID: SM31
        Given: An 8x8 model and a tensor with zero batch elements.
        When: Predict a frame.
        Expect: ValueError states that axes must be nonempty.
        Why: A prediction requires at least one example.
        """
        model = SNO(1, 1, 8, hidden_channels=4, n_layers=1)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            model(torch.empty(0, 1, 8, 8))

    def test_missing_batch_dimension_is_rejected(self):
        """This test aims to verify that SNO rejects a history without a batch dimension.

        Test ID: SM32
        Given: A tensor shaped (channels, height, width).
        When: Predict a frame.
        Expect: ValueError describes the required four-dimensional shape.
        Why: The model must distinguish the batch from time and field channels.
        """
        model = SNO(1, 1, 8, hidden_channels=4, n_layers=1)
        with self.assertRaisesRegex(ValueError, "shape"):
            model(torch.empty(1, 8, 8))

    def test_shear_schedule_cannot_be_changed_through_fourier_modes(self):
        """This test aims to verify that SNO rejects changes to Fourier mode counts.

        Test ID: SM33
        Given: A model with a fixed shearlet schedule.
        When: Assign a new Fourier n_modes value.
        Expect: AttributeError identifies the shear schedule instead.
        Why: Fourier mode settings must not silently pretend to alter shearlet coverage.
        """
        model = SNO(1, 1, 8, hidden_channels=4, n_layers=1)
        with self.assertRaisesRegex(AttributeError, "shear schedule"):
            model.n_modes = (4, 4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_prediction_matches_cpu(self):
        """This test aims to verify that SNO computes matching predictions on CPU and CUDA.

        Test ID: SM34
        Given: Matching SNO models and the same history on CPU and CUDA.
        When: Predict the next frame on each device.
        Expect: Predictions agree within float32 tolerance.
        Why: Moving shearlet buffers and parameters to a GPU must preserve model behavior.
        """
        model = SNO(3, 2, 16, hidden_channels=4, n_layers=2)
        gpu = deepcopy(model).cuda()
        history = torch.randn(1, 6, 16, 16)
        torch.testing.assert_close(
            gpu(history.cuda()).cpu(), model(history), rtol=2e-4, atol=2e-5
        )

    @unittest.skipUnless(L is not None, "Lightning is not installed")
    def test_lightning_two_workers_synchronize_weights(self):
        """This test aims to verify that Lightning synchronizes SNO weights across two workers.

        Test ID: SM35
        Given: A SNO and two CPU workers with different examples.
        When: Lightning runs one distributed training step.
        Expect: The learned shearlet weights update and agree across workers.
        Why: Multi-device training must synchronize the substituted spectral blocks.
        """
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
                pass
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        torch.manual_seed(404)
        history = torch.randn(4, 2, 8, 8)
        targets = torch.roll(history[:, -1:], 1, -1)
        loader = DataLoader(TensorDataset(history, targets), batch_size=1)
        trainer = L.Trainer(
            accelerator="cpu",
            devices=2,
            strategy="ddp_fork",
            max_steps=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(LightningSNO(), train_dataloaders=loader)


if __name__ == "__main__":
    unittest.main()
