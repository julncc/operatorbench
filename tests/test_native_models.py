"""Check native rectangular grids and stationary model conditioning."""

import math
import unittest
from unittest.mock import patch

import torch

from operatorbench.layers import StreamWarp
from operatorbench.layers.stream_warp import _smooth
from operatorbench.models import LSNO, SNO


def small_lsno(**options):
    """Construct a cheap two-field rectangular transport operator."""
    settings = {
        "history": 2,
        "channels_per_frame": 2,
        "grid_size": (8, 12),
        "static_channels": 1,
        "core_width": 2,
        "core_layers": 1,
        "warp_flows": 1,
        "warp_width": 2,
        "warp_modes": 2,
        "warp_layers": 1,
        "warp_sigma": 0.5,
        "warp_steps": 1,
    }
    settings.update(options)
    return LSNO(**settings)


def conditioned_history():
    """Make distinguishable dynamic histories and a fixed spatial mask."""
    dynamic = torch.arange(4 * 8 * 12, dtype=torch.float32).reshape(1, 4, 8, 12) / 384
    mask = -1 - torch.arange(8 * 12, dtype=torch.float32).reshape(1, 1, 8, 12) / 96
    return torch.cat((dynamic, mask), dim=1)


def shifted_mapping():
    """Map each rectangular pixel to its next periodic horizontal neighbor."""
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, 8), torch.linspace(-1, 1, 12), indexing="ij"
    )
    return torch.stack((x + 2 / 11, y), dim=-1).unsqueeze(0)


class NativeSNOTests(unittest.TestCase):
    def test_rectangular_conditioned_output_shape(self):
        """This test aims to verify that SNO predicts dynamic channels on a rectangle.

        Test ID: NMOD01
        Given: Two two-channel frames and one static channel on an 8x12 grid.
        When: Apply a conditioned SNO to all five input channels.
        Expect: A float32 next frame with two channels on the same 8x12 grid.
        Why: A geometry input must not become a predicted field or force resampling.
        """
        model = SNO(2, 2, (8, 12), static_channels=1, hidden_channels=2, n_layers=1)
        output = model(torch.randn(1, 5, 8, 12))
        self.assertEqual(output.shape, (1, 2, 8, 12))
        self.assertEqual(output.dtype, torch.float32)

    def test_static_channel_receives_gradient(self):
        """This test aims to verify that SNO uses static conditioning differentiably.

        Test ID: NMOD02
        Given: A seeded SNO and a five-channel rectangular input requiring gradients.
        When: Backpropagate the squared prediction sum.
        Expect: Finite, nonzero gradients in the final static input channel.
        Why: Accepting the extra width alone must not leave the mask disconnected.
        """
        torch.manual_seed(851)
        model = SNO(2, 2, (8, 12), static_channels=1, hidden_channels=2, n_layers=1)
        history = torch.randn(1, 5, 8, 12, requires_grad=True)
        model(history).square().sum().backward()
        self.assertTrue(torch.isfinite(history.grad[:, -1]).all())
        self.assertGreater(history.grad[:, -1].abs().sum().item(), 0)


class NativeLSNOTests(unittest.TestCase):
    def test_transport_predictor_receives_static_conditioning(self):
        """This test aims to verify that LSNO conditions its flow predictor on the mask.

        Test ID: NMOD03
        Given: Four dynamic channels followed by a distinct stationary mask.
        When: Observe the tensor entering the real transport predictor.
        Expect: Exactly the full five-channel supplied input.
        Why: Geometry must inform the learned transport as well as the correction.
        """
        model = small_lsno()
        history = conditioned_history()
        received = []
        handle = model.warp.register_forward_pre_hook(
            lambda module, inputs: received.append(inputs[0].detach().clone())
        )
        model(history)
        handle.remove()
        torch.testing.assert_close(received[0], history, rtol=0, atol=0)

    def test_core_receives_transported_dynamics_and_stationary_mask(self):
        """This test aims to verify that LSNO preserves the mask in its native frame.

        Test ID: NMOD04
        Given: Distinct dynamics and mask, with transport fixed to one horizontal pixel.
        When: Observe the tensor entering the correction core.
        Expect: Shifted dynamic channels followed by the original unshifted mask.
        Why: Stationary geometry must not move with the transported physical state.
        """
        model = small_lsno()
        history = conditioned_history()
        received = []
        handle = model.core.register_forward_pre_hook(
            lambda module, inputs: received.append(inputs[0].detach().clone())
        )
        zero_velocity = torch.zeros(1, 2, 8, 12)
        with patch.object(
            model.warp, "forward", return_value=(shifted_mapping(), [zero_velocity])
        ):
            model(history)
        handle.remove()
        expected = torch.cat(
            (torch.roll(history[:, :4], -1, -1), history[:, 4:]), dim=1
        )
        torch.testing.assert_close(received[0], expected, rtol=0, atol=2e-6)
        torch.testing.assert_close(received[0][:, 4:], history[:, 4:], rtol=0, atol=0)

    def test_prediction_and_alignment_use_latest_dynamic_frame(self):
        """This test aims to verify that LSNO excludes masks from its residual frame.

        Test ID: NMOD05
        Given: Two dynamic fields, one mask and a known one-pixel transport map.
        When: Apply LSNO with its initially zero correction projection.
        Expect: Prediction and z_last equal the shifted latest two dynamic fields.
        Why: Taking the final input channels would silently predict a mask as state.
        """
        model = small_lsno()
        history = conditioned_history()
        zero_velocity = torch.zeros(1, 2, 8, 12)
        with patch.object(
            model.warp, "forward", return_value=(shifted_mapping(), [zero_velocity])
        ):
            prediction, auxiliary = model(history)
        expected = torch.roll(history[:, 2:4], -1, -1)
        torch.testing.assert_close(prediction, expected, rtol=0, atol=2e-6)
        torch.testing.assert_close(auxiliary["z_last"], expected, rtol=0, atol=2e-6)

    def test_conditioned_transport_only_output_excludes_mask(self):
        """This test aims to verify that LSNO transport-only mode predicts dynamic fields.

        Test ID: NMOD06
        Given: A masked LSNO with identity transport and warp_only enabled.
        When: Replace the core with a failing dependency and predict a frame.
        Expect: The latest two dynamic fields without evaluating the core.
        Why: A conditioning channel must not change the transport-only output contract.
        """
        model = small_lsno()
        model.warp_only = True
        history = conditioned_history()
        with patch.object(
            model.core, "forward", side_effect=AssertionError("core ran")
        ):
            prediction, _ = model(history)
        torch.testing.assert_close(prediction, history[:, 2:4], rtol=0, atol=2e-6)

    def test_static_correction_receives_gradient(self):
        """This test aims to verify that LSNO learns corrections from static conditioning.

        Test ID: NMOD07
        Given: A seeded LSNO with a nonzero correction projection and a masked input.
        When: Backpropagate the squared prediction sum.
        Expect: Finite, nonzero gradients in the static input channel.
        Why: The fixed mask must remain connected to the correction model.
        """
        torch.manual_seed(852)
        model = small_lsno()
        with torch.no_grad():
            model.core.proj[-1].weight.normal_(0, 0.1)
        history = torch.randn(1, 5, 8, 12, requires_grad=True)
        model(history)[0].square().sum().backward()
        self.assertTrue(torch.isfinite(history.grad[:, -1]).all())
        self.assertGreater(history.grad[:, -1].abs().sum().item(), 0)

    def test_scalar_smoothing_transfers_independently_per_axis(self):
        """This test aims to verify that LSNO scales Gaussian widths per spatial axis.

        Test ID: NMOD08
        Given: Scalar training sigma 1 on an 8x24 grid and inference on 16x24.
        When: Construct the transferred model.
        Expect: Height sigma 2 and width sigma 1 in inference pixels.
        Why: A change of height must not change the physical smoothing along width.
        """
        model = small_lsno(grid_size=(16, 24), train_grid_size=(8, 24), warp_sigma=1)
        self.assertEqual(model.warp.sigma, (2.0, 1.0))

    def test_default_smoothing_uses_each_native_axis(self):
        """This test aims to verify that LSNO defaults Gaussian widths per native axis.

        Test ID: NMOD09
        Given: A 16x24 inference grid without a requested Gaussian width.
        When: Construct LSNO.
        Expect: Pixel sigmas 16/64 and 24/64 along height and width.
        Why: Defaults must preserve the same domain-relative scale on a rectangle.
        """
        model = small_lsno(grid_size=(16, 24), warp_sigma=None)
        self.assertEqual(model.warp.sigma, (0.25, 0.375))

    def test_pair_smoothing_transfers_each_training_scale(self):
        """This test aims to verify that LSNO transfers separately supplied Gaussian widths.

        Test ID: NMOD10
        Given: Training sigmas (0.5, 4) on 8x48 and inference on 16x24.
        When: Construct LSNO with the explicit pair.
        Expect: Inference sigmas (1, 2).
        Why: Anisotropic smoothing settings must retain their per-axis meaning.
        """
        model = small_lsno(
            grid_size=(16, 24), train_grid_size=(8, 48), warp_sigma=(0.5, 4)
        )
        self.assertEqual(model.warp.sigma, (1.0, 2.0))


class AnisotropicWarpTests(unittest.TestCase):
    def test_gaussian_matches_independent_periodic_impulse(self):
        """This test aims to verify that Gaussian smoothing uses both requested pixel widths.

        Test ID: NMOD11
        Given: An impulse on an 8x12 grid and Gaussian sigmas (0.5, 1).
        When: Apply the separable circular Gaussian.
        Expect: The independently normalized two-dimensional discrete Gaussian wraps at seams.
        Why: A shape test cannot detect exchanged or accidentally isotropic kernels.
        """
        impulse = torch.zeros(1, 1, 8, 12)
        impulse[0, 0, 0, 0] = 1
        vertical = [math.exp(-0.5 * (offset / 0.5) ** 2) for offset in range(-2, 3)]
        horizontal = [math.exp(-0.5 * offset**2) for offset in range(-3, 4)]
        expected = torch.zeros_like(impulse)
        for y, value_y in zip(range(-2, 3), vertical):
            for x, value_x in zip(range(-3, 4), horizontal):
                expected[0, 0, y % 8, x % 12] += (
                    value_y * value_x / (sum(vertical) * sum(horizontal))
                )
        torch.testing.assert_close(
            _smooth(impulse, (0.5, 1)), expected, rtol=0, atol=3e-8
        )

    def test_kernel_fit_checks_the_corresponding_axis(self):
        """This test aims to verify that StreamWarp accepts kernels fitting each separate axis.

        Test ID: NMOD12
        Given: A 4x16 grid and sigmas (0.5, 4), with radii (2, 12).
        When: Predict velocities using one Fourier mode.
        Expect: A finite velocity field retaining the 4x16 native shape.
        Why: Comparing both radii with the shorter axis would reject a valid rectangle.
        """
        warp = StreamWarp(1, flows=1, width=2, modes=1, layers=1, sigma=(0.5, 4))
        velocity = warp.velocities(torch.ones(1, 1, 4, 16))[0]
        self.assertEqual(velocity.shape, (1, 2, 4, 16))
        self.assertTrue(torch.isfinite(velocity).all())

    def test_kernel_exceeding_one_axis_is_rejected(self):
        """This test aims to verify that StreamWarp rejects a Gaussian radius exceeding its axis.

        Test ID: NMOD13
        Given: A 4x16 grid and height sigma 2 requiring radius 6.
        When: Predict velocities.
        Expect: ValueError identifies the Gaussian sigma.
        Why: Circular padding cannot wrap more than one complete height.
        """
        warp = StreamWarp(1, modes=1, sigma=(2, 0.5))
        with self.assertRaisesRegex(ValueError, "sigma"):
            warp.velocities(torch.ones(1, 1, 4, 16))

    def test_sigma_pair_requires_two_values(self):
        """This test aims to verify that StreamWarp requires exactly two anisotropic widths.

        Test ID: NMOD14
        Given: Empty, one-value and three-value sigma sequences.
        When: Construct the warp.
        Expect: ValueError names sigma for every malformed pair.
        Why: Per-axis interpretation must be explicit and unambiguous.
        """
        for sigma in ([], [1], [1, 2, 3]):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(ValueError, "sigma"):
                StreamWarp(1, sigma=sigma)

    def test_sigma_pair_requires_real_nonboolean_values(self):
        """This test aims to verify that StreamWarp requires real numeric Gaussian widths.

        Test ID: NMOD15
        Given: A sigma pair containing True, a string or None.
        When: Construct the warp.
        Expect: TypeError identifies sigma.
        Why: Kernel widths must not depend on implicit numeric conversion.
        """
        for sigma in ((True, 1), (1, "2"), (1, None)):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(TypeError, "sigma"):
                StreamWarp(1, sigma=sigma)

    def test_sigma_pair_requires_finite_values(self):
        """This test aims to verify that StreamWarp rejects nonfinite anisotropic widths.

        Test ID: NMOD16
        Given: A sigma pair containing infinity or NaN.
        When: Construct the warp.
        Expect: ValueError requires finite sigma.
        Why: Nonfinite Gaussian widths cannot produce a valid smoothing kernel.
        """
        for sigma in ((float("inf"), 1), (1, float("nan"))):
            with (
                self.subTest(sigma=sigma),
                self.assertRaisesRegex(ValueError, "finite"),
            ):
                StreamWarp(1, sigma=sigma)

    def test_sigma_pair_requires_positive_values(self):
        """This test aims to verify that StreamWarp rejects nonpositive anisotropic widths.

        Test ID: NMOD17
        Given: A sigma pair containing zero or a negative width.
        When: Construct the warp.
        Expect: ValueError requires positive sigma.
        Why: Gaussian normalization divides by both pixel widths.
        """
        for sigma in ((0, 1), (1, -0.5)):
            with (
                self.subTest(sigma=sigma),
                self.assertRaisesRegex(ValueError, "positive"),
            ):
                StreamWarp(1, sigma=sigma)


class ConditioningCountTests(unittest.TestCase):
    def test_static_channel_count_requires_integer(self):
        """This test aims to verify that SNO and LSNO require integer conditioning widths.

        Test ID: NMOD18
        Given: Static channel counts True, 1.0 or None.
        When: Construct either model.
        Expect: TypeError names static_channels.
        Why: The declared lifting width must not use implicit channel-count conversion.
        """
        for model_type in (SNO, LSNO):
            for count in (True, 1.0, None):
                with (
                    self.subTest(model=model_type.__name__, count=count),
                    self.assertRaisesRegex(TypeError, "static_channels"),
                ):
                    model_type(1, 1, (8, 12), static_channels=count)

    def test_static_channel_count_requires_nonnegative_value(self):
        """This test aims to verify that SNO and LSNO reject negative conditioning widths.

        Test ID: NMOD19
        Given: Static channel count -1.
        When: Construct either model.
        Expect: ValueError names static_channels.
        Why: Zero means absent conditioning; negative channel counts have no meaning.
        """
        for model_type in (SNO, LSNO):
            with (
                self.subTest(model=model_type.__name__),
                self.assertRaisesRegex(ValueError, "static_channels"),
            ):
                model_type(1, 1, (8, 12), static_channels=-1)
