"""Check the learned shearlet multiplier against analytical and reference results."""

from pathlib import Path
import socket
import sys
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    import lightning as L
except ImportError:
    L = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "lsno-bench-github" / "lsno-bench")
)

from lsno_bench import lsno_v2 as reference
from operatorbench.layers import ShearletConv2d, default_shears

if L is not None:

    class LightningLayer(L.LightningModule):
        """Small training harness for the distributed layer check."""

        def __init__(self):
            super().__init__()
            self.layer = ShearletConv2d(1, 8, shears=(1,))
            self.register_buffer("initial_weight", self.layer.weight.detach().clone())

        def training_step(self, batch, batch_idx):
            x, target = batch
            return (self.layer(x) - target).square().mean()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

        def on_train_end(self):
            weights = self.all_gather(self.layer.weight.detach())
            torch.testing.assert_close(weights[0], weights[1])
            if torch.equal(weights[0], self.initial_weight):
                raise AssertionError("training did not update the weights")


def reference_layer(channels, size, reference_size=None, shears=None):
    """Construct the matching reference layer, cleaning undefined empty bands."""
    reference_size = size if reference_size is None else reference_size
    shears = default_shears(reference_size) if shears is None else shears
    basis = reference.band_basis_ref(
        size, shears, reference_size, limit=size != reference_size
    )
    basis = torch.complex(torch.nan_to_num(basis.real), torch.nan_to_num(basis.imag))
    return reference.ShearletConvPlus(channels, basis)


def legacy_layer(channels, size, shears):
    """Restore the basis used by the reference for forward and gradient comparisons."""
    layer = ShearletConv2d(channels, size, shears=shears)
    layer.set_extra_state({"reference_size": size, "shears": shears})
    return layer


class ShearletConvolutionTests(unittest.TestCase):
    def test_initial_weights_match_reference(self):
        """This test aims to verify that ShearletConv2d initializes weights like the reference layer.

        Test ID: SC01
        Given: A fixed PyTorch seed, three channels and a 16x16 grid.
        When: Initialize each layer from the same seed.
        Expect: Every learned weight is identical.
        Why: A comparison should start from the same reference distribution and draw order.
        """
        torch.manual_seed(31)
        actual = ShearletConv2d(3, 16, shears=(1, 2))
        torch.manual_seed(31)
        expected = reference_layer(3, 16, shears=(1, 2))
        torch.testing.assert_close(actual.weight, expected.M, rtol=0, atol=0)

    def test_prediction_matches_reference(self):
        """This test aims to verify that ShearletConv2d matches the reference prediction.

        Test ID: SC02
        Given: Matching weights and float32 inputs on a 16x16 grid.
        When: Apply both layers.
        Expect: Their output tensors agree within float32 tolerance.
        Why: The new layer must use the same learned frequency multiplier.
        """
        torch.manual_seed(32)
        actual = legacy_layer(3, 16, shears=(1, 2))
        expected = reference_layer(3, 16, shears=(1, 2))
        with torch.no_grad():
            expected.M.copy_(actual.weight)
        x = torch.randn(2, 3, 16, 16)
        torch.testing.assert_close(actual(x), expected(x), rtol=2e-5, atol=2e-6)

    def test_input_gradients_match_reference(self):
        """This test aims to verify that ShearletConv2d produces the reference input gradient.

        Test ID: SC03
        Given: Matching layers and two independent copies of the same 16x16 input.
        When: Backpropagate the squared output sum through each layer.
        Expect: Their input gradients agree within float32 tolerance.
        Why: Earlier model layers must receive the same training signal.
        """
        torch.manual_seed(33)
        actual = legacy_layer(2, 16, shears=(1, 2))
        expected = reference_layer(2, 16, shears=(1, 2))
        with torch.no_grad():
            expected.M.copy_(actual.weight)
        x = torch.randn(2, 2, 16, 16, requires_grad=True)
        reference_x = x.detach().clone().requires_grad_()
        actual(x).square().sum().backward()
        expected(reference_x).square().sum().backward()
        torch.testing.assert_close(x.grad, reference_x.grad, rtol=2e-5, atol=2e-5)

    def test_weight_gradients_match_reference(self):
        """This test aims to verify that ShearletConv2d produces the reference weight gradient.

        Test ID: SC04
        Given: Matching layers and a float32 input on a 16x16 grid.
        When: Backpropagate the squared output sum through each layer.
        Expect: Their learned weight gradients agree within float32 tolerance.
        Why: The trainable spectral weights must receive the intended update signal.
        """
        torch.manual_seed(34)
        actual = legacy_layer(2, 16, shears=(1, 2))
        expected = reference_layer(2, 16, shears=(1, 2))
        with torch.no_grad():
            expected.M.copy_(actual.weight)
        x = torch.randn(2, 2, 16, 16)
        actual(x).square().sum().backward()
        expected(x).square().sum().backward()
        torch.testing.assert_close(
            actual.weight.grad, expected.M.grad, rtol=2e-5, atol=2e-5
        )

    def test_lowpass_weight_maps_constant_fields(self):
        """This test aims to verify that ShearletConv2d applies the lowpass weight to constant fields.

        Test ID: SC05
        Given: One channel, constant input three and all weights zero except a lowpass weight of two.
        When: Apply the convolution on an 8x8 grid.
        Expect: Every output value is six.
        Why: The zero-frequency multiplier has an independently known spatial result.
        """
        layer = ShearletConv2d(1, 8, shears=(1,))
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[0, 0, 0, 0] = 2
        torch.testing.assert_close(
            layer(torch.full((1, 1, 8, 8), 3.0)), torch.full((1, 1, 8, 8), 6.0)
        )

    def test_transferred_weights_match_reference(self):
        """This test aims to verify that ShearletConv2d transfers trained weights to a finer grid.

        Test ID: SC06
        Given: Weights from an 8x8 layer and a 16x16 layer using the same reference and schedule.
        When: Load the saved weights into the finer layer and evaluate the same input in the reference layer.
        Expect: The transferred predictions agree within float32 tolerance.
        Why: Resolution transfer must retain the learned weights and use the reference cutoff.
        """
        torch.manual_seed(35)
        trained = legacy_layer(2, 8, shears=(1, 2))
        transferred = ShearletConv2d(2, 16, reference_size=8, shears=(1, 2))
        transferred.load_state_dict(trained.state_dict())
        expected = reference_layer(2, 16, reference_size=8, shears=(1, 2))
        with torch.no_grad():
            expected.M.copy_(trained.weight)
        x = torch.randn(2, 2, 16, 16)
        torch.testing.assert_close(transferred(x), expected(x), rtol=2e-5, atol=2e-6)

    def test_buffers_follow_device(self):
        """This test aims to verify that ShearletConv2d moves its basis with the module.

        Test ID: SC07
        Given: A shearlet convolution and an available CUDA device.
        When: Move the layer to CUDA.
        Expect: Both basis buffers and the learned weights are on CUDA.
        Why: Lightning moves modules to their assigned devices for multi-GPU training.
        """
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        layer = ShearletConv2d(2, 8).cuda()
        self.assertEqual(layer.weight.device.type, "cuda")
        self.assertEqual(layer.basis_real.device.type, "cuda")
        self.assertEqual(layer.basis_imag.device.type, "cuda")

    def test_basis_is_not_saved_in_state_dict(self):
        """This test aims to verify that ShearletConv2d excludes the basis arrays from its state dictionary.

        Test ID: SC08
        Given: A shearlet convolution with computed basis buffers.
        When: Inspect its state dictionary.
        Expect: It contains the weight and construction settings, but no basis arrays.
        Why: A new grid must rebuild its own basis while loading the learned weights.
        """
        self.assertEqual(
            set(ShearletConv2d(2, 8).state_dict()), {"weight", "_extra_state"}
        )

    def test_rejects_state_with_different_shear_schedule(self):
        """This test aims to verify that ShearletConv2d rejects weights from a different shear schedule.

        Test ID: SC19
        Given: Two layers with schedules (1, 2) and (2, 1), which have the same band count.
        When: Load the first layer's weights into the second.
        Expect: RuntimeError identifies incompatible construction settings.
        Why: Equal parameter shapes do not make the two band orderings interchangeable.
        """
        trained = ShearletConv2d(1, 8, shears=(1, 2))
        other = ShearletConv2d(1, 8, shears=(2, 1))
        with self.assertRaisesRegex(RuntimeError, "reference_size and shears"):
            other.load_state_dict(trained.state_dict())

    def test_rejects_state_with_different_reference_size(self):
        """This test aims to verify that ShearletConv2d rejects weights from a different reference size.

        Test ID: SC20
        Given: Two layers with the same grid and schedule, but reference sizes 8 and 16.
        When: Load the first layer's weights into the second.
        Expect: RuntimeError identifies incompatible construction settings.
        Why: Different reference grids produce different basis statistics and frequency cutoffs.
        """
        trained = ShearletConv2d(1, 8, shears=(1,))
        other = ShearletConv2d(1, 8, reference_size=16, shears=(1,))
        with self.assertRaisesRegex(RuntimeError, "reference_size and shears"):
            other.load_state_dict(trained.state_dict())

    def test_channels_require_positive_values(self):
        """This test aims to verify that ShearletConv2d rejects nonpositive channel counts.

        Test ID: SC09
        Given: Channel counts of zero and negative one.
        When: Construct the layer with each count.
        Expect: ValueError identifies the invalid count.
        Why: A channel dimension must contain at least one channel.
        """
        for value in (0, -1):
            with (
                self.subTest(channels=value),
                self.assertRaisesRegex(ValueError, "channels"),
            ):
                ShearletConv2d(value, 8)

    def test_channels_require_integer(self):
        """This test aims to verify that ShearletConv2d rejects noninteger channel counts.

        Test ID: SC15
        Given: Channel counts True and 1.5.
        When: Construct the layer with each count.
        Expect: TypeError identifies the invalid count.
        Why: A channel dimension must be an explicit integer.
        """
        for value in (True, 1.5):
            with (
                self.subTest(channels=value),
                self.assertRaisesRegex(TypeError, "channels"),
            ):
                ShearletConv2d(value, 8)

    def test_rejects_wrong_input_grid(self):
        """This test aims to verify that ShearletConv2d rejects an input with the wrong grid.

        Test ID: SC10
        Given: A two-channel 8x8 layer and an input with an 8x9 grid.
        When: Apply the layer to the input.
        Expect: ValueError describes the required shape.
        Why: The fixed basis must be applied to its matching frequency grid.
        """
        with self.assertRaisesRegex(ValueError, "shape"):
            ShearletConv2d(2, 8)(torch.zeros(1, 2, 8, 9))

    def test_rejects_wrong_input_channels(self):
        """This test aims to verify that ShearletConv2d rejects an input with the wrong channels.

        Test ID: SC16
        Given: A two-channel layer and a three-channel input.
        When: Apply the layer to the input.
        Expect: ValueError describes the required shape.
        Why: Each spectral weight mixes a fixed number of channels.
        """
        with self.assertRaisesRegex(ValueError, "shape"):
            ShearletConv2d(2, 8)(torch.zeros(1, 3, 8, 8))

    def test_rejects_wrong_input_rank(self):
        """This test aims to verify that ShearletConv2d rejects an input missing the batch dimension.

        Test ID: SC17
        Given: A two-channel layer and an input shaped (2, 8, 8).
        When: Apply the layer to the input.
        Expect: ValueError describes the required shape.
        Why: A model must supply an explicit batch dimension.
        """
        with self.assertRaisesRegex(ValueError, "shape"):
            ShearletConv2d(2, 8)(torch.zeros(2, 8, 8))

    def test_rejects_empty_batch(self):
        """This test aims to verify that ShearletConv2d rejects an empty batch.

        Test ID: SC18
        Given: A two-channel layer and an input shaped (0, 2, 8, 8).
        When: Apply the layer to the input.
        Expect: ValueError reports that the batch must be nonempty.
        Why: The Fourier operation requires actual input examples.
        """
        with self.assertRaisesRegex(ValueError, "nonempty"):
            ShearletConv2d(2, 8)(torch.zeros(0, 2, 8, 8))

    def test_rejects_wrong_input_dtype(self):
        """This test aims to verify that ShearletConv2d rejects unsupported input precision.

        Test ID: SC11
        Given: A float64 input to a float32 shearlet layer.
        When: Apply the layer.
        Expect: TypeError requests float32.
        Why: The fixed float32 basis and weights require an explicit precision contract.
        """
        layer = ShearletConv2d(1, 8)
        with self.assertRaisesRegex(TypeError, "float32"):
            layer(torch.zeros(1, 1, 8, 8, dtype=torch.float64))

    def test_rejects_nontensor_input(self):
        """This test aims to verify that ShearletConv2d rejects non-tensor inputs.

        Test ID: SC12
        Given: A nested Python list instead of a tensor.
        When: Apply the layer.
        Expect: TypeError requests a torch.Tensor.
        Why: The layer must not silently convert an input or choose its device.
        """
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            ShearletConv2d(1, 8)([[1]])

    def test_weights_use_float32_when_default_dtype_changes(self):
        """This test aims to verify that ShearletConv2d initializes float32 weights.

        Test ID: SC14
        Given: PyTorch's default floating dtype is float64.
        When: Construct a shearlet convolution.
        Expect: Its weights still use float32.
        Why: A global default must not conflict with the layer's float32 basis and inputs.
        """
        previous = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, previous)
        torch.set_default_dtype(torch.float64)
        self.assertEqual(ShearletConv2d(1, 8).weight.dtype, torch.float32)

    @unittest.skipUnless(L is not None, "Lightning is not installed")
    def test_lightning_distributed_training_synchronizes_weights(self):
        """This test aims to verify that Lightning synchronizes shearlet weights across workers.

        Test ID: SC13
        Given: Two CPU workers and different examples assigned to each worker.
        When: Lightning runs one distributed training step.
        Expect: Both workers have the same updated weights at the end.
        Why: Distributed training must synchronize learned spectral parameters.
        """
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
                pass
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        model = LightningLayer()
        inputs = torch.arange(4 * 8 * 8, dtype=torch.float32).reshape(4, 1, 8, 8) / 256
        loader = DataLoader(
            TensorDataset(inputs, torch.zeros_like(inputs)), batch_size=1
        )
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
        trainer.fit(model, train_dataloaders=loader)


if __name__ == "__main__":
    unittest.main()
