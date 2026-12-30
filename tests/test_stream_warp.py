"""Check the periodic stream-function warp and its reference behavior."""

from pathlib import Path
from copy import deepcopy
import socket
import sys
import unittest
from unittest.mock import patch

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

from lsno_bench import models as reference
from operatorbench.layers import StreamWarp, periodic_sample

if L is not None:

    class LightningWarp(L.LightningModule):
        """Train a warp briefly to check distributed parameter synchronization."""

        def __init__(self):
            super().__init__()
            self.warp = StreamWarp(
                1, flows=1, width=2, modes=2, layers=1, sigma=0.5, steps=1
            )
            with torch.no_grad():
                self.warp.proj[-1].weight.normal_(0, 0.1)
            for name in ("w1", "w2"):
                weight = getattr(self.warp.spec[0], name)
                self.register_buffer(
                    f"initial_{name}", torch.view_as_real(weight.detach()).clone()
                )

        def training_step(self, batch, batch_idx):
            field, target = batch
            mapping, _ = self.warp(field)
            return (periodic_sample(field, mapping) - target).square().mean()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

        def on_train_end(self):
            for name in ("w1", "w2"):
                weight = getattr(self.warp.spec[0], name)
                values = self.all_gather(torch.view_as_real(weight.detach()))
                torch.testing.assert_close(values[0], values[1])
                if torch.equal(values[0], getattr(self, f"initial_{name}")):
                    raise AssertionError(f"the {name} spectral weights did not update")


def matching_warps():
    """Make two nontrivial warps with matching parameters and frequency modes."""
    torch.manual_seed(104)
    actual = StreamWarp(
        2, flows=2, width=3, modes=3, layers=2, sigma=0.7, steps=3, scale=2
    )
    expected = reference.Warp(
        2, K=2, width=3, modes=3, layers=2, sigma=0.7, steps=3, scale=2.0
    )
    with torch.no_grad():
        expected.proj[-1].weight.normal_(0, 0.1)
        expected.proj[-1].bias.normal_(0, 0.1)
        actual.lift.load_state_dict(expected.lift.state_dict())
        actual.pw.load_state_dict(expected.pw.state_dict())
        actual.proj.load_state_dict(expected.proj.state_dict())
        actual.scale.copy_(expected.scale)
        for layer, ref_layer in zip(actual.spec, expected.spec):
            layer.load_state_dict(ref_layer.state_dict())
    return actual, expected


def identity(height, width):
    """Create coordinates with align-corners pixel spacing."""
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, height), torch.linspace(-1, 1, width), indexing="ij"
    )
    return torch.stack((x, y), dim=-1).unsqueeze(0)


class PeriodicSamplingTests(unittest.TestCase):
    def test_identity_sampling_preserves_values(self):
        """This test aims to verify that periodic_sample preserves a field at identity coordinates.

        Test ID: SW01
        Given: A 6x7 field with distinct pixel values.
        When: Sample its grid coordinates using bilinear or bicubic interpolation.
        Expect: The output agrees with the input within float32 tolerance.
        Why: The identity map must preserve the supplied field.
        """
        field = torch.arange(42, dtype=torch.float32).reshape(1, 1, 6, 7)
        for mode in ("bilinear", "bicubic"):
            with self.subTest(mode=mode):
                torch.testing.assert_close(
                    periodic_sample(field, identity(6, 7), mode=mode),
                    field,
                    rtol=0,
                    atol=3e-5,
                )

    def test_one_pixel_translation_wraps(self):
        """This test aims to verify that periodic_sample wraps a one-pixel horizontal translation.

        Test ID: SW02
        Given: A 6x7 field and coordinates shifted by 2/(7-1).
        When: Sample the field at the shifted coordinates.
        Expect: Values shift left by one pixel with the first column wrapping to the last.
        Why: The sampler must use the actual seven-pixel periodic length.
        """
        field = torch.arange(42, dtype=torch.float32).reshape(1, 1, 6, 7)
        grid = identity(6, 7)
        grid[..., 0] += 2 / 6
        torch.testing.assert_close(
            periodic_sample(field, grid), torch.roll(field, -1, -1), rtol=0, atol=1e-5
        )

    def test_fractional_translation_interpolates_across_seam(self):
        """This test aims to verify that periodic_sample interpolates across the periodic seam.

        Test ID: SW03
        Given: Columns [0, 1, 2, 3] repeated along both rows.
        When: Sample halfway between the last and first columns.
        Expect: The interpolated value is 1.5.
        Why: Fractional paths crossing the boundary must use values on both sides.
        """
        field = torch.tensor([[[[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]]])
        grid = torch.tensor([[[[2 * 3.5 / 3 - 1, -1.0]]]])
        torch.testing.assert_close(
            periodic_sample(field, grid), torch.tensor([[[[1.5]]]]), rtol=0, atol=1e-6
        )

    def test_periodic_sampler_matches_reference_bicubic(self):
        """This test aims to verify that periodic_sample matches the reference bicubic interpolation.

        Test ID: SW04
        Given: A 6x7 random field and coordinates inside and outside its domain.
        When: Sample both implementations in bicubic mode.
        Expect: Results are equal within float32 tolerance.
        Why: The eventual transported field must use the intended interpolation formula.
        """
        torch.manual_seed(105)
        field = torch.randn(2, 2, 6, 7)
        grid = torch.randn(2, 5, 8, 2) * 3
        actual = periodic_sample(field, grid, mode="bicubic")
        expected = reference.L.periodic_sample_bicubic(field, grid)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_bilinear_coordinates_receive_gradients(self):
        """This test aims to verify that periodic_sample differentiates with respect to coordinates.

        Test ID: SW27
        Given: A field that increases by one per horizontal pixel and an interior coordinate.
        When: Backpropagate through a bilinear sample.
        Expect: The horizontal coordinate gradient is 1.5 on a four-pixel grid.
        Why: The transport predictor must receive gradients through sampled field values.
        """
        field = torch.tensor([[[[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]]])
        grid = torch.tensor([[[[0.0, 0.0]]]], requires_grad=True)
        periodic_sample(field, grid).sum().backward()
        torch.testing.assert_close(
            grid.grad, torch.tensor([[[[1.5, 0.0]]]]), rtol=0, atol=1e-6
        )

    def test_invalid_interpolation_mode_is_rejected(self):
        """This test aims to verify that periodic_sample rejects an unsupported interpolation mode.

        Test ID: SW05
        Given: A valid field and grid, and mode 'nearest'.
        When: Sample the field.
        Expect: ValueError names the supported modes.
        Why: An unsupported choice must not silently use a different interpolation.
        """
        with self.assertRaisesRegex(ValueError, "mode"):
            periodic_sample(torch.ones(1, 1, 6, 6), identity(6, 6), mode="nearest")

    def test_grid_batch_must_match_field(self):
        """This test aims to verify that periodic_sample rejects a grid with a different batch size.

        Test ID: SW06
        Given: A field with two examples and a grid with one example.
        When: Sample the field.
        Expect: ValueError identifies the required batch agreement.
        Why: Coordinates must be supplied explicitly for every field.
        """
        with self.assertRaisesRegex(ValueError, "same batch"):
            periodic_sample(torch.ones(2, 1, 6, 6), identity(6, 6))

    def test_grid_dtype_must_match_field(self):
        """This test aims to verify that periodic_sample rejects coordinates with a different dtype.

        Test ID: SW07
        Given: A float32 field and float64 grid.
        When: Sample the field.
        Expect: TypeError names the dtype mismatch.
        Why: Interpolation must not silently change precision.
        """
        with self.assertRaisesRegex(TypeError, "same dtype"):
            periodic_sample(torch.ones(1, 1, 6, 6), identity(6, 6).double())


class StreamWarpTests(unittest.TestCase):
    def test_initialized_parameters_match_reference(self):
        """This test aims to verify that StreamWarp initializes parameters like the reference warp.

        Test ID: SW30
        Given: Identical settings for a single-channel warp and the same PyTorch random seed.
        When: Construct each warp.
        Expect: The original parameters match exactly and the extra drift head is zero.
        Why: The Fourier weights must use the same initialization and draw order as the reference.
        """
        torch.manual_seed(106)
        actual = StreamWarp(
            1, flows=2, width=3, modes=2, layers=2, sigma=0.7, steps=3, scale=2.0
        )
        torch.manual_seed(106)
        expected = reference.L.StreamWarp(
            K=2, width=3, modes=2, layers=2, sigma=0.7, steps=3, scale=2.0
        )
        actual_parameters = dict(actual.named_parameters())
        reference_parameters = dict(expected.named_parameters())
        self.assertEqual(
            actual_parameters.keys(),
            reference_parameters.keys() | {"drift.weight", "drift.bias"},
        )
        for parameter in actual.drift.parameters():
            torch.testing.assert_close(
                parameter, torch.zeros_like(parameter), rtol=0, atol=0
            )
        for name in reference_parameters:
            with self.subTest(parameter=name):
                torch.testing.assert_close(
                    actual_parameters[name], reference_parameters[name], rtol=0, atol=0
                )

    def test_initial_map_is_identity(self):
        """This test aims to verify that StreamWarp initially returns the identity map.

        Test ID: SW08
        Given: A newly initialized two-flow warp and two 8x10 inputs.
        When: Predict the map.
        Expect: Every map equals the grid's identity coordinates.
        Why: The zero-initialized stream projection starts transport without displacement.
        """
        warp = StreamWarp(1, flows=2, modes=2, sigma=0.5, steps=3)
        mapping, _ = warp(torch.randn(2, 1, 8, 10))
        torch.testing.assert_close(
            mapping, identity(8, 10).expand(2, -1, -1, -1), rtol=0, atol=0
        )

    def test_initial_velocities_are_zero(self):
        """This test aims to verify that StreamWarp initially predicts zero velocities.

        Test ID: SW09
        Given: A newly initialized two-flow warp and an 8x8 input.
        When: Predict its velocities.
        Expect: Both velocity fields are zero.
        Why: No initial transport should be introduced before the stream projection learns.
        """
        warp = StreamWarp(1, flows=2, modes=2, sigma=0.5)
        for velocity in warp.velocities(torch.randn(1, 1, 8, 8)):
            torch.testing.assert_close(
                velocity, torch.zeros_like(velocity), rtol=0, atol=0
            )

    def test_velocities_match_reference(self):
        """This test aims to verify that StreamWarp predicts the reference velocities.

        Test ID: SW10
        Given: Matching nonzero warp parameters and two-channel 12x13 inputs.
        When: Predict velocities with both implementations.
        Expect: Corresponding velocity fields agree within float32 tolerance.
        Why: The Fourier blocks must reproduce the intended stream predictor.
        """
        actual, expected = matching_warps()
        field = torch.randn(2, 2, 12, 13)
        for velocity, reference_velocity in zip(
            actual.velocities(field), expected.velocities(field)
        ):
            torch.testing.assert_close(
                velocity, reference_velocity, rtol=2e-5, atol=2e-6
            )

    def test_fourier_blocks_match_reference_at_minimum_grids(self):
        """This test aims to verify that StreamWarp keeps the reference Fourier blocks on small grids.

        Test ID: SW28
        Given: One mode on a 2x2 grid and two modes on a 4x3 or 5x3 grid.
        When: Apply matching warp and reference spectral layers.
        Expect: Their predictions agree within float32 tolerance.
        Why: The convolution must include the correct real-FFT frequencies on small grids.
        """
        for modes, height, width in ((1, 2, 2), (2, 4, 3), (2, 5, 3)):
            with self.subTest(modes=modes):
                actual = StreamWarp(1, width=2, modes=modes, layers=1, sigma=0.5).spec[
                    0
                ]
                expected = reference.L.SpectralConv(2, modes)
                actual.load_state_dict(expected.state_dict())
                field = torch.randn(1, 2, height, width)
                torch.testing.assert_close(
                    actual(field), expected(field), rtol=2e-5, atol=2e-6
                )

    def test_map_matches_reference(self):
        """This test aims to verify that StreamWarp composes the reference flow maps.

        Test ID: SW11
        Given: Matching nonzero warp parameters and a two-channel 12x13 input.
        When: Predict each composed coordinate map.
        Expect: The maps agree within float32 tolerance.
        Why: Scaling, squaring and flow composition must preserve the reference operation.
        """
        actual, expected = matching_warps()
        field = torch.randn(1, 2, 12, 13)
        torch.testing.assert_close(
            actual(field)[0], expected(field)[0], rtol=2e-5, atol=2e-6
        )

    def test_input_gradient_matches_reference(self):
        """This test aims to verify that StreamWarp produces the reference input gradient.

        Test ID: SW12
        Given: Matching nonzero warp parameters and separate copies of a 12x13 input.
        When: Backpropagate the squared map sum in each implementation.
        Expect: Input gradients agree within float32 tolerance.
        Why: Training must propagate the map's loss back to preceding model components.
        """
        actual, expected = matching_warps()
        field = torch.randn(1, 2, 12, 13, requires_grad=True)
        other = field.detach().clone().requires_grad_()
        actual(field)[0].square().sum().backward()
        expected(other)[0].square().sum().backward()
        torch.testing.assert_close(field.grad, other.grad, rtol=1e-4, atol=2e-6)

    def test_lifting_weight_gradient_matches_reference(self):
        """This test aims to verify that StreamWarp produces the reference lifting gradient.

        Test ID: SW13
        Given: Matching nonzero warp parameters and a 12x13 input.
        When: Backpropagate the squared map sum in each implementation.
        Expect: Their lifting-layer weight gradients agree within float32 tolerance.
        Why: The learned stream predictor must receive the intended training signal.
        """
        actual, expected = matching_warps()
        field = torch.randn(1, 2, 12, 13)
        actual(field)[0].square().sum().backward()
        expected(field)[0].square().sum().backward()
        torch.testing.assert_close(
            actual.lift.weight.grad, expected.lift.weight.grad, rtol=1e-4, atol=2e-6
        )

    def test_fourier_weight_gradient_matches_reference(self):
        """This test aims to verify that StreamWarp produces the reference Fourier weight gradient.

        Test ID: SW26
        Given: Matching nonzero warp parameters and a 12x13 input.
        When: Backpropagate the squared map sum in each implementation.
        Expect: Gradients of the positive and negative Fourier blocks match the reference.
        Why: Both sets of learned Fourier frequencies must receive the intended training signal.
        """
        actual, expected = matching_warps()
        field = torch.randn(1, 2, 12, 13)
        actual(field)[0].square().sum().backward()
        expected(field)[0].square().sum().backward()
        torch.testing.assert_close(
            actual.spec[0].w2.grad, expected.spec[0].w2.grad, rtol=1e-4, atol=2e-6
        )
        torch.testing.assert_close(
            actual.spec[0].w1.grad, expected.spec[0].w1.grad, rtol=1e-4, atol=2e-6
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_map_matches_cpu(self):
        """This test aims to verify that StreamWarp computes the same map on CPU and CUDA.

        Test ID: SW29
        Given: Matching nonzero stream warps and an identical 12x13 field on each device.
        When: Compute the map on CPU and on CUDA.
        Expect: The maps agree within float32 tolerance.
        Why: Moving the module to a GPU must preserve its numerical behavior.
        """
        warp, _ = matching_warps()
        gpu_warp = deepcopy(warp).cuda()
        field = torch.randn(1, 2, 12, 13)
        torch.testing.assert_close(
            gpu_warp(field.cuda())[0].cpu(), warp(field)[0], rtol=2e-4, atol=2e-5
        )

    def test_velocity_is_discretely_divergence_free(self):
        """This test aims to verify that StreamWarp constructs discretely divergence-free velocities.

        Test ID: SW14
        Given: A warp with nonzero stream and drift projections on a 12x13 grid.
        When: Apply the same periodic central differences to its velocity components.
        Expect: The discrete divergence is zero within float32 tolerance.
        Why: Taking the perpendicular gradient of a stream function should cancel divergence.
        """
        warp, _ = matching_warps()
        with torch.no_grad():
            warp.drift.bias.copy_(torch.tensor([0.1, -0.2, -0.3, 0.4]))
        velocity = warp.velocities(torch.randn(1, 2, 12, 13))[0]
        dx = (
            (torch.roll(velocity[:, 0], -1, -1) - torch.roll(velocity[:, 0], 1, -1))
            * 12
            / 4
        )
        dy = (
            (torch.roll(velocity[:, 1], -1, -2) - torch.roll(velocity[:, 1], 1, -2))
            * 11
            / 4
        )
        torch.testing.assert_close(dx + dy, torch.zeros_like(dx), rtol=0, atol=2e-5)

    def test_constant_velocity_integrates_to_same_displacement(self):
        """This test aims to verify that StreamWarp integrates a constant velocity over unit time.

        Test ID: SW15
        Given: A constant horizontal velocity 0.3 and vertical velocity -0.2.
        When: Apply four scaling-and-squaring steps.
        Expect: The displacement equals the supplied velocity at every point.
        Why: Constant translation is an independently known flow solution.
        """
        warp = StreamWarp(1, modes=2, sigma=0.5, steps=4)
        velocity = torch.empty(1, 2, 8, 10)
        velocity[:, 0].fill_(0.3)
        velocity[:, 1].fill_(-0.2)
        torch.testing.assert_close(warp.exp_disp(velocity), velocity, rtol=0, atol=1e-6)

    def test_constant_flows_compose_to_translation_sum(self):
        """This test aims to verify that StreamWarp composes two constant flows.

        Test ID: SW16
        Given: Horizontal translation 0.2 followed by vertical translation -0.3.
        When: Compose their maps.
        Expect: The output coordinates equal the identity plus both translations.
        Why: Composition must retain the contribution of every predicted flow.
        """
        warp = StreamWarp(1, flows=2, modes=2, sigma=0.5, steps=3)
        first = torch.zeros(1, 2, 8, 8)
        second = torch.zeros_like(first)
        first[:, 0] = 0.2
        second[:, 1] = -0.3
        with patch.object(warp, "velocities", return_value=[first, second]):
            mapping, _ = warp(torch.ones(1, 1, 8, 8))
        expected = identity(8, 8) + torch.tensor([0.2, -0.3])
        torch.testing.assert_close(mapping, expected, rtol=0, atol=1e-6)

    def test_odd_height_matches_reference(self):
        """This test aims to verify that StreamWarp matches the reference on an odd-height grid.

        Test ID: SW17
        Given: Matching nonzero warps and a 9x8 field with two input channels.
        When: Predict the map on each implementation.
        Expect: The maps agree within float32 tolerance.
        Why: Fourier blocks must preserve the reference behavior for odd heights.
        """
        actual, expected = matching_warps()
        field = torch.randn(1, 2, 9, 8)
        torch.testing.assert_close(
            actual(field)[0], expected(field)[0], rtol=2e-5, atol=2e-6
        )

    def test_grid_must_fit_modes(self):
        """This test aims to verify that StreamWarp rejects a grid too small for its Fourier modes.

        Test ID: SW18
        Given: An 8x8 field and five modes.
        When: Predict velocities.
        Expect: ValueError identifies the grid as too small for the modes.
        Why: The requested positive and negative frequency blocks must fit without overlap.
        """
        with self.assertRaisesRegex(ValueError, "modes"):
            StreamWarp(1, modes=5, sigma=0.5)(torch.ones(1, 1, 8, 8))

    def test_grid_must_fit_smoothing_kernel(self):
        """This test aims to verify that StreamWarp rejects a grid too small for Gaussian padding.

        Test ID: SW19
        Given: An 8x8 field, two modes and Gaussian sigma 4.
        When: Predict velocities.
        Expect: ValueError identifies the grid as too small for sigma.
        Why: Circular padding cannot wrap a kernel radius larger than the field.
        """
        with self.assertRaisesRegex(ValueError, "sigma"):
            StreamWarp(1, modes=2, sigma=4)(torch.ones(1, 1, 8, 8))

    def test_wrong_input_channels_are_rejected(self):
        """This test aims to verify that StreamWarp rejects the wrong number of input channels.

        Test ID: SW20
        Given: A two-channel warp and a one-channel input.
        When: Predict velocities.
        Expect: ValueError reports the expected channel count.
        Why: The lifting layer must receive the configured input history.
        """
        with self.assertRaisesRegex(ValueError, "2 channels"):
            StreamWarp(2, modes=2, sigma=0.5)(torch.ones(1, 1, 8, 8))

    def test_nonpositive_sigma_is_rejected(self):
        """This test aims to verify that StreamWarp rejects nonpositive Gaussian sigma.

        Test ID: SW21
        Given: Sigma zero or minus one.
        When: Construct a warp.
        Expect: ValueError requires a positive sigma.
        Why: The Gaussian kernel divides by sigma.
        """
        for sigma in (0, -1):
            with (
                self.subTest(sigma=sigma),
                self.assertRaisesRegex(ValueError, "sigma must be positive"),
            ):
                StreamWarp(1, sigma=sigma)

    def test_nonfinite_real_settings_are_rejected(self):
        """This test aims to verify that StreamWarp rejects nonfinite real settings.

        Test ID: SW22
        Given: NaN sigma or infinite scale.
        When: Construct a warp.
        Expect: ValueError identifies the nonfinite setting.
        Why: Such values cannot produce finite Gaussian or velocity calculations.
        """
        for setting in ({"sigma": float("nan")}, {"scale": float("inf")}):
            with (
                self.subTest(setting=setting),
                self.assertRaisesRegex(ValueError, "finite"),
            ):
                StreamWarp(1, **setting)

    def test_negative_steps_are_rejected(self):
        """This test aims to verify that StreamWarp rejects a negative squaring-step count.

        Test ID: SW23
        Given: A requested step count of minus one.
        When: Construct a warp.
        Expect: ValueError requires a nonnegative count.
        Why: Scaling and squaring cannot perform a negative number of iterations.
        """
        with self.assertRaisesRegex(ValueError, "steps"):
            StreamWarp(1, steps=-1)

    def test_noninteger_modes_are_rejected(self):
        """This test aims to verify that StreamWarp rejects a noninteger mode count.

        Test ID: SW24
        Given: A mode count of 2.5 or True.
        When: Construct a warp.
        Expect: TypeError requires an integer mode count.
        Why: A Fourier frequency count must not depend on implicit conversion.
        """
        for modes in (2.5, True):
            with self.subTest(modes=modes), self.assertRaisesRegex(TypeError, "modes"):
                StreamWarp(1, modes=modes)

    @unittest.skipUnless(L is not None, "Lightning is not installed")
    def test_lightning_distributed_training_synchronizes_parameters(self):
        """This test aims to verify that Lightning can train StreamWarp on two workers.

        Test ID: SW25
        Given: Two CPU workers and a warp with complex Fourier weights.
        When: Lightning runs one distributed training step.
        Expect: The Fourier weights update and agree across workers.
        Why: Multi-device training must support and synchronize every warp parameter.
        """
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
                pass
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        fields = torch.arange(4 * 8 * 8, dtype=torch.float32).reshape(4, 1, 8, 8) / 256
        targets = torch.roll(fields, 1, -1)
        loader = DataLoader(TensorDataset(fields, targets), batch_size=1)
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
        trainer.fit(LightningWarp(), train_dataloaders=loader)


if __name__ == "__main__":
    unittest.main()
