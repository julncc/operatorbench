"""Independent numerical answers and reference checks for trajectory metrics."""

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "lsno-bench-github" / "lsno-bench")
)

from operatorbench.training import metrics
from lsno_bench import metrics as reference_metrics


class ErrorMetricTests(unittest.TestCase):
    def test_l1_averages_trajectory_norms(self):
        """This test aims to verify that l1_error averages complete trajectory L1 norms.

        Test ID: MT01
        Given: Two trajectories with errors [1, -2] and [4, 0].
        When: Compute l1_error.
        Expect: The mean of 3 and 4, namely 3.5.
        Why: L1 is a sum within each trajectory, not elementwise MAE.
        """
        prediction = torch.tensor([1.0, -2.0, 4.0, 0.0]).reshape(2, 2, 1, 1, 1)
        self.assertEqual(
            metrics.l1_error(prediction, torch.zeros_like(prediction)).item(), 3.5
        )

    def test_l2_averages_trajectory_norms(self):
        """This test aims to verify that l2_error averages complete trajectory Euclidean norms.

        Test ID: MT02
        Given: Two trajectories with errors [3, 4] and [0, 2].
        When: Compute l2_error.
        Expect: The mean of 5 and 2, namely 3.5.
        Why: A global norm or RMSE would apply a different reduction.
        """
        prediction = torch.tensor([3.0, 4.0, 0.0, 2.0]).reshape(2, 2, 1, 1, 1)
        self.assertEqual(
            metrics.l2_error(prediction, torch.zeros_like(prediction)).item(), 3.5
        )

    def test_full_relative_averages_individual_ratios(self):
        """This test aims to verify that relative_l2_full averages per-trajectory ratios.

        Test ID: MT03
        Given: Reference trajectories [3, 4] and [0, 2], with errors [0, 5] and [0, 1].
        When: Compute relative_l2_full.
        Expect: The mean of 1 and 0.5, namely 0.75.
        Why: A ratio of global norms would weight trajectories differently.
        """
        target = torch.tensor([3.0, 4.0, 0.0, 2.0]).reshape(2, 2, 1, 1, 1)
        error = torch.tensor([0.0, 5.0, 0.0, 1.0]).reshape_as(target)
        self.assertEqual(metrics.relative_l2_full(target + error, target).item(), 0.75)

    def test_per_step_relative_averages_each_time(self):
        """This test aims to verify that relative_l2_per_step averages ratios at each time.

        Test ID: MT04
        Given: References [[2, 4], [4, 8]] and corresponding errors [[1, 2], [4, 2]].
        When: Compute relative_l2_per_step.
        Expect: The two time-step scores are [0.75, 0.375].
        Why: Keeping time separate exposes changes in forecast accuracy.
        """
        target = torch.tensor([2.0, 4.0, 4.0, 8.0]).reshape(2, 2, 1, 1, 1)
        error = torch.tensor([1.0, 2.0, 4.0, 2.0]).reshape_as(target)
        torch.testing.assert_close(
            metrics.relative_l2_per_step(target + error, target),
            torch.tensor([0.75, 0.375]),
        )

    def test_full_relative_matches_reference(self):
        """This test aims to verify that relative_l2_full matches the reference on nonzero multichannel trajectories.

        Test ID: MT05
        Given: Seeded float32 predictions and strictly positive references with shape (3, 4, 5, 6, 2).
        When: Compare the full relative errors.
        Expect: Both implementations return the same value to float32 tolerance.
        Why: The evaluation score must preserve the reference reduction.
        """
        generator = torch.Generator().manual_seed(31)
        target = 1 + torch.rand((3, 4, 5, 6, 2), generator=generator)
        prediction = torch.rand(target.shape, generator=generator)
        self.assertAlmostEqual(
            metrics.relative_l2_full(prediction, target).item(),
            reference_metrics.rel_l2_full(prediction, target),
            places=6,
        )

    def test_per_step_relative_matches_reference(self):
        """This test aims to verify that relative_l2_per_step matches the reference on multichannel trajectories.

        Test ID: MT06
        Given: Seeded float32 predictions and strictly positive references with shape (3, 4, 5, 6, 2).
        When: Compare the relative errors at each time.
        Expect: Both implementations agree at float32 tolerance.
        Why: Forecast curves must use the reference's per-sample ratio and batch mean.
        """
        generator = torch.Generator().manual_seed(32)
        target = 1 + torch.rand((3, 4, 5, 6, 2), generator=generator)
        prediction = torch.rand(target.shape, generator=generator)
        torch.testing.assert_close(
            metrics.relative_l2_per_step(prediction, target),
            torch.tensor(reference_metrics.rel_l2_per_step(prediction, target)),
        )

    def test_full_relative_rejects_zero_trajectory(self):
        """This test aims to verify that relative_l2_full rejects a zero reference trajectory.

        Test ID: MT07
        Given: A batch with one nonzero and one all-zero reference trajectory.
        When: Compute its full relative error.
        Expect: ValueError names the nonzero trajectory-norm requirement.
        Why: The ratio for the zero trajectory is mathematically undefined.
        """
        target = torch.tensor([1.0, 0.0]).reshape(2, 1, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "nonzero reference norm.*trajectory"):
            metrics.relative_l2_full(target, target)

    def test_per_step_relative_rejects_zero_frame(self):
        """This test aims to verify that relative_l2_per_step rejects a zero reference frame.

        Test ID: MT08
        Given: A nonzero trajectory whose second reference frame is all zero.
        When: Compute per-step relative error.
        Expect: ValueError names the nonzero frame-norm requirement.
        Why: A nonzero trajectory norm does not make every frame ratio defined.
        """
        target = torch.tensor([1.0, 0.0]).reshape(1, 2, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "nonzero reference norm.*frame"):
            metrics.relative_l2_per_step(target, target)

    def test_error_rejects_broadcastable_shapes(self):
        """This test aims to verify that error metrics reject different tensor shapes.

        Test ID: MT09
        Given: A prediction with two trajectories and a reference with one.
        When: Call each error metric.
        Expect: ValueError requires the same shape.
        Why: Broadcasting would compare a trajectory against the wrong target silently.
        """
        prediction = torch.ones(2, 1, 1, 1, 1)
        target = torch.ones(1, 1, 1, 1, 1)
        for metric in (
            metrics.l1_error,
            metrics.l2_error,
            metrics.relative_l2_full,
            metrics.relative_l2_per_step,
        ):
            with (
                self.subTest(metric=metric.__name__),
                self.assertRaisesRegex(ValueError, "same shape"),
            ):
                metric(prediction, target)

    def test_error_rejects_dtype_mismatch(self):
        """This test aims to verify that error metrics reject mixed input dtypes.

        Test ID: MT10
        Given: Identical trajectory shapes in float32 and float64.
        When: Compute l2_error.
        Expect: ValueError requires matching dtypes and devices.
        Why: Silent promotion can alter numerical comparisons and runtime.
        """
        with self.assertRaisesRegex(ValueError, "same dtype and device"):
            metrics.l2_error(
                torch.ones(1, 1, 1, 1, 1),
                torch.ones(1, 1, 1, 1, 1, dtype=torch.float64),
            )

    def test_metric_rejects_non_tensor(self):
        """This test aims to verify that metrics reject inputs that are not tensors.

        Test ID: MT11
        Given: A Python list as the prediction.
        When: Compute l1_error.
        Expect: TypeError identifies prediction as requiring a tensor.
        Why: Implicit conversion would hide input ownership and device choice.
        """
        with self.assertRaisesRegex(TypeError, "prediction must be a torch.Tensor"):
            metrics.l1_error([1], torch.ones(1, 1, 1, 1, 1))

    def test_metric_rejects_unsupported_dtype(self):
        """This test aims to verify that metrics reject unsupported tensor dtypes.

        Test ID: MT12
        Given: Integer, boolean, complex or half-precision predictions.
        When: Compute l1_error.
        Expect: TypeError requires float32 or float64.
        Why: These metrics have not been verified for other precisions or complex fields.
        """
        for dtype in (torch.int64, torch.bool, torch.complex64, torch.float16):
            with (
                self.subTest(dtype=dtype),
                self.assertRaisesRegex(TypeError, "float32 or float64"),
            ):
                metrics.l1_error(
                    torch.ones(1, 1, 1, 1, 1, dtype=dtype), torch.ones(1, 1, 1, 1, 1)
                )

    def test_metric_rejects_empty_or_incorrect_axes(self):
        """This test aims to verify that error metrics require five nonempty axes.

        Test ID: MT13
        Given: A four-dimensional tensor or an empty trajectory batch.
        When: Compute l1_error.
        Expect: ValueError identifies the five-axis layout requirement.
        Why: Empty averages and ambiguous trajectory axes have no defined score.
        """
        for prediction in (torch.ones(1, 1, 1, 1), torch.ones(0, 1, 1, 1, 1)):
            with (
                self.subTest(shape=prediction.shape),
                self.assertRaisesRegex(ValueError, "5 nonempty axes"),
            ):
                metrics.l1_error(prediction, prediction)

    def test_metric_rejects_nonfinite_input(self):
        """This test aims to verify that error metrics reject nonfinite field values.

        Test ID: MT14
        Given: A reference containing NaN, positive infinity or negative infinity.
        When: Compute l2_error.
        Expect: ValueError identifies the nonfinite reference.
        Why: Invalid data must not silently contaminate evaluation.
        """
        for value in (float("nan"), float("inf"), -float("inf")):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "reference must contain finite"),
            ):
                metrics.l2_error(
                    torch.ones(1, 1, 1, 1, 1), torch.full((1, 1, 1, 1, 1), value)
                )

    def test_metric_rejects_overflowed_result(self):
        """This test aims to verify that l1_error rejects overflow during reduction.

        Test ID: MT15
        Given: Two finite float32 errors of 3e38 in one trajectory.
        When: Compute l1_error.
        Expect: ValueError reports the nonfinite result.
        Why: Finite inputs can still produce an unrepresentable metric.
        """
        prediction = torch.full((1, 2, 1, 1, 1), 3e38)
        with self.assertRaisesRegex(ValueError, "metric result must be finite"):
            metrics.l1_error(prediction, torch.zeros_like(prediction))

    def test_relative_rejects_overflowed_target_norm(self):
        """This test aims to verify that relative_l2_full rejects an overflowed target norm.

        Test ID: MT16
        Given: A float32 reference with four finite values of 3e38 and an identical prediction.
        When: Compute the full relative error.
        Expect: ValueError reports the nonfinite norm.
        Why: Dividing by an overflowed norm would silently return a misleading zero.
        """
        target = torch.full((1, 4, 1, 1, 1), 3e38)
        with self.assertRaisesRegex(ValueError, "metric result must be finite"):
            metrics.relative_l2_full(target, target)

    def test_relative_error_retains_gradients(self):
        """This test aims to verify that relative_l2_full retains prediction gradients.

        Test ID: MT17
        Given: One reference value 2 and a differentiable prediction 3.
        When: Backpropagate the relative L2 score.
        Expect: The prediction gradient is 1/2.
        Why: A metric used during optimization must not detach the computation.
        """
        prediction = torch.tensor([3.0], requires_grad=True).reshape(1, 1, 1, 1, 1)
        target = torch.full_like(prediction, 2.0)
        (gradient,) = torch.autograd.grad(
            metrics.relative_l2_full(prediction, target), prediction
        )
        self.assertEqual(gradient.item(), 0.5)

    def test_metrics_preserve_float64(self):
        """This test aims to verify that error metrics preserve float64 precision.

        Test ID: MT18
        Given: Float64 prediction and nonzero reference trajectories.
        When: Compute each error metric.
        Expect: Every output has float64 dtype.
        Why: Converting to float32 would discard requested precision.
        """
        target = torch.ones(1, 2, 1, 1, 1, dtype=torch.float64)
        for metric in (
            metrics.l1_error,
            metrics.l2_error,
            metrics.relative_l2_full,
            metrics.relative_l2_per_step,
        ):
            with self.subTest(metric=metric.__name__):
                self.assertEqual(metric(target * 2, target).dtype, torch.float64)


class EnergySpectrumTests(unittest.TestCase):
    def test_constant_field_is_dc_power(self):
        """This test aims to verify that energy_spectrum puts constant-field power at zero frequency.

        Test ID: MT19
        Given: Two constant 4x6 fields, both equal to 3.
        When: Compute the spectrum.
        Expect: The zero-frequency bin is 9 and all other bins are zero.
        Why: FFT normalization must preserve mean squared field amplitude.
        """
        spectrum = metrics.energy_spectrum(
            torch.full((2, 4, 6), 3.0, dtype=torch.float64)
        )
        torch.testing.assert_close(
            spectrum,
            torch.tensor([9.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64),
            atol=1e-28,
            rtol=0,
        )

    def test_cosine_power_is_in_expected_shell(self):
        """This test aims to verify that energy_spectrum places a cosine's power at its wavenumber.

        Test ID: MT20
        Given: A 6x8 field cos(2*pi*2*x/8).
        When: Compute its spectrum.
        Expect: Shell 2 has power 1/2 and every other shell is zero to float64 FFT tolerance.
        Why: Fourier normalization and positive/negative frequency contributions must agree.
        """
        x = torch.arange(8, dtype=torch.float64)
        fields = torch.cos(2 * math.pi * 2 * x / 8).repeat(1, 6, 1)
        spectrum = metrics.energy_spectrum(fields)
        expected = torch.zeros_like(spectrum)
        expected[2] = 0.5
        torch.testing.assert_close(spectrum, expected, atol=1e-28, rtol=1e-14)

    def test_corner_nyquist_is_included(self):
        """This test aims to verify that energy_spectrum includes a corner Nyquist frequency.

        Test ID: MT21
        Given: A 4x4 alternating checkerboard of plus and minus one.
        When: Compute its spectrum.
        Expect: Shell 3 contains all its unit power.
        Why: Omitting high-frequency corner shells loses real represented signal power.
        """
        y, x = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
        fields = (1 - 2 * ((x + y) % 2)).to(torch.float64).unsqueeze(0)
        torch.testing.assert_close(
            metrics.energy_spectrum(fields),
            torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64),
        )

    def test_spectrum_obeys_parseval_for_odd_rectangular_batch(self):
        """This test aims to verify that energy_spectrum retains the total power of rectangular fields.

        Test ID: MT22
        Given: Two seeded float64 fields of shape 5x8.
        When: Sum all spectrum shells.
        Expect: The sum equals the fields' mean squared amplitude to float64 FFT tolerance.
        Why: Parseval's identity detects omitted modes or incorrect normalization.
        """
        fields = torch.randn(
            (2, 5, 8), generator=torch.Generator().manual_seed(3), dtype=torch.float64
        )
        torch.testing.assert_close(
            metrics.energy_spectrum(fields).sum(),
            fields.square().mean(),
            rtol=1e-14,
            atol=1e-14,
        )

    def test_spectrum_matches_reference_bins(self):
        """This test aims to verify that energy_spectrum matches the reference in its returned shells.

        Test ID: MT23
        Given: Three seeded float32 8x8 scalar fields.
        When: Compare bins zero through three with the reference spectrum.
        Expect: The shared bins agree to float32 FFT tolerance.
        Why: Extending the spectrum must preserve the reference's existing shell values.
        """
        fields = torch.randn((3, 8, 8), generator=torch.Generator().manual_seed(8))
        expected = torch.tensor(reference_metrics.energy_spectrum(fields))
        torch.testing.assert_close(
            metrics.energy_spectrum(fields)[: len(expected)],
            expected,
            rtol=1e-6,
            atol=1e-7,
        )

    def test_spectrum_averages_batch_power(self):
        """This test aims to verify that energy_spectrum averages power across fields.

        Test ID: MT24
        Given: Two constant fields with amplitudes one and three.
        When: Compute their spectrum.
        Expect: The zero-frequency bin contains (1 squared + 3 squared)/2 = 5.
        Why: Averaging the fields before squaring would lose sample variation.
        """
        fields = torch.stack((torch.ones(4, 4), torch.full((4, 4), 3.0)))
        self.assertEqual(metrics.energy_spectrum(fields)[0].item(), 5.0)

    def test_spectrum_rejects_nonfinite_fields(self):
        """This test aims to verify that energy_spectrum rejects nonfinite scalar fields.

        Test ID: MT25
        Given: A field with one NaN grid value.
        When: Compute its spectrum.
        Expect: ValueError identifies the nonfinite fields.
        Why: A single NaN contaminates every Fourier coefficient.
        """
        fields = torch.ones(1, 4, 4)
        fields[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "fields must contain finite"):
            metrics.energy_spectrum(fields)

    def test_spectrum_retains_gradients(self):
        """This test aims to verify that energy_spectrum retains gradients through shell aggregation.

        Test ID: MT26
        Given: A constant 2x2 differentiable field of ones.
        When: Backpropagate the sum of the spectrum.
        Expect: Every grid value has gradient 1/2.
        Why: The spectrum's power reduction should remain usable in differentiable calculations.
        """
        fields = torch.ones(1, 2, 2, requires_grad=True)
        (gradient,) = torch.autograd.grad(metrics.energy_spectrum(fields).sum(), fields)
        torch.testing.assert_close(gradient, torch.full_like(fields, 0.5))

    def test_cuda_spectrum_matches_cpu(self):
        """This test aims to verify that energy_spectrum produces the same result on CUDA and CPU.

        Test ID: MT27
        Given: The same seeded float32 scalar fields on CUDA and CPU.
        When: Compute each spectrum.
        Expect: The CUDA output remains on its input device and agrees with CPU within float32 tolerance.
        Why: Frequency masks and accumulators must work on the field's device.
        """
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        fields = torch.randn((2, 4, 6), generator=torch.Generator().manual_seed(7))
        actual = metrics.energy_spectrum(fields.cuda())
        self.assertEqual(actual.device.type, "cuda")
        torch.testing.assert_close(
            actual.cpu(), metrics.energy_spectrum(fields), rtol=1e-5, atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
