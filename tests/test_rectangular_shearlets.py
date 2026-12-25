"""Check native rectangular shearlet construction and channel mixing."""

import unittest

import torch

from operatorbench.layers import ShearletConv2d, default_shears
from operatorbench.layers import shearlet_basis, shearlet_windows
from operatorbench.utils import grid_shape


class GridShapeTests(unittest.TestCase):
    def test_square_integer_becomes_two_axes(self):
        """This test aims to verify that grid_shape expands a square integer.

        Test ID: RSH01
        Given: A square size of eight.
        When: Resolve its two-axis grid shape.
        Expect: The immutable tuple (8, 8).
        Why: Existing square configurations must retain their spatial meaning.
        """
        self.assertEqual(grid_shape(8, "grid_size"), (8, 8))

    def test_pair_is_copied_to_immutable_axes(self):
        """This test aims to verify that grid_shape copies a mutable grid pair.

        Test ID: RSH02
        Given: A caller-owned list [8, 14].
        When: Resolve the shape and then change the caller's first axis.
        Expect: The returned tuple remains (8, 14).
        Why: Model grids cannot change through later configuration mutation.
        """
        supplied = [8, 14]
        shape = grid_shape(supplied, "grid_size")
        supplied[0] = 12
        self.assertIsInstance(shape, tuple)
        self.assertEqual(shape, (8, 14))

    def test_pair_requires_exactly_two_axes(self):
        """This test aims to verify that grid_shape rejects a pair with wrong length.

        Test ID: RSH03
        Given: Empty, one-axis and three-axis sequences.
        When: Resolve each as a two-dimensional grid.
        Expect: ValueError names grid_size and the two-dimension requirement.
        Why: Extra or missing dimensions cannot be silently interpreted.
        """
        for shape in ([], (8,), [8, 10, 12]):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "grid_size.*two dimensions"):
                    grid_shape(shape, "grid_size")

    def test_axes_require_nonboolean_python_integers(self):
        """This test aims to verify that grid_shape rejects noninteger grid axes.

        Test ID: RSH04
        Given: A float, string or boolean as either axis or the square size.
        When: Resolve each proposed grid.
        Expect: TypeError names grid_size.
        Why: Grid dimensions must not rely on implicit numerical conversion.
        """
        for size in (True, 8.0, "8", (True, 8), (8, False), (8.0, 8), (8, "10")):
            with self.subTest(size=size):
                with self.assertRaisesRegex(TypeError, "grid_size"):
                    grid_shape(size, "grid_size")

    def test_each_axis_has_at_least_two_points(self):
        """This test aims to verify that grid_shape rejects a spatial axis below two.

        Test ID: RSH05
        Given: A square or rectangular grid with an axis of minus one, zero or one.
        When: Resolve each proposed grid.
        Expect: ValueError names grid_size and the minimum of two points.
        Why: Every represented spatial direction needs a nontrivial grid.
        """
        for small in (-1, 0, 1):
            for size in (small, (small, 8), (8, small)):
                with self.subTest(size=size):
                    with self.assertRaisesRegex(ValueError, "grid_size.*at least 2"):
                        grid_shape(size, "grid_size")


class RectangularShearletTests(unittest.TestCase):
    def test_default_schedule_uses_largest_axis(self):
        """This test aims to verify that default_shears uses the largest grid axis.

        Test ID: RSH06
        Given: Rectangles spanning sizes 128 and 129 in either orientation.
        When: Choose the default shear schedules.
        Expect: Each includes the seventh scale used for size 129.
        Why: The longer grid axis must retain the large-grid directional schedule.
        """
        for shape in ((128, 129), (129, 128)):
            with self.subTest(shape=shape):
                self.assertEqual(default_shears(shape), (1, 1, 2, 2, 4, 4, 8))

    def test_windows_cover_all_rectangular_frequencies(self):
        """This test aims to verify that rectangular shearlet_windows has unit power coverage.

        Test ID: RSH07
        Given: Even 8x14 and odd 9x7 native grids with shear counts (1, 2).
        When: Sum the squared windows over all bands.
        Expect: A value of one at every stored rFFT frequency.
        Why: Rectangular Fourier corners and edge modes must not lose amplitude.
        """
        for height, width in ((8, 14), (9, 7)):
            with self.subTest(shape=(height, width)):
                windows = shearlet_windows((height, width), (1, 2))
                self.assertEqual(windows.shape, (13, height, width // 2 + 1))
                torch.testing.assert_close(
                    windows.square().sum(0),
                    torch.ones(height, width // 2 + 1),
                    rtol=2e-6,
                    atol=2e-6,
                )

    def test_rectangular_dc_remains_in_lowpass(self):
        """This test aims to verify that rectangular shearlet_windows assigns DC to lowpass.

        Test ID: RSH08
        Given: An 8x14 rectangle with shear counts (1, 2).
        When: Inspect the zero frequency in every ordered band.
        Expect: Only the first band equals one; the other twelve equal zero.
        Why: Constant fields require an unchanged explicit low-frequency component.
        """
        expected = torch.zeros(13)
        expected[0] = 1
        torch.testing.assert_close(
            shearlet_windows((8, 14), (1, 2))[:, 0, 0], expected, rtol=0, atol=0
        )

    def test_square_pair_preserves_exact_bank_and_basis(self):
        """This test aims to verify that square-pair shearlets preserve integer-grid values.

        Test ID: RSH09
        Given: Equivalent square declarations eight and (8, 8).
        When: Construct their windows and four-term bases on the native grid.
        Expect: Every CPU float32 and complex64 entry is exactly equal.
        Why: Rectangular support must not alter generated square experiments.
        """
        torch.testing.assert_close(
            shearlet_windows(8), shearlet_windows((8, 8)), rtol=0, atol=0
        )
        torch.testing.assert_close(
            shearlet_basis(8), shearlet_basis((8, 8)), rtol=0, atol=0
        )

    def test_transfer_cutoff_uses_both_reference_axes(self):
        """This test aims to verify that rectangular shearlet_basis limits each reference axis.

        Test ID: RSH10
        Given: A 16x28 evaluation grid referencing an 8x14 training grid.
        When: Sum its first basis terms across bands.
        Expect: Unit coverage only at |ky| < 4 and kx < 7, with zero elsewhere.
        Why: Resolution transfer cannot use the height cutoff for both directions.
        """
        basis = shearlet_basis((16, 28), reference_size=(8, 14), shears=(1, 2))
        expected = torch.zeros(16, 15)
        expected[:4, :7] = 1
        expected[-3:, :7] = 1
        torch.testing.assert_close(
            basis[:, 0].real.sum(0), expected, rtol=2e-6, atol=2e-6
        )
        self.assertEqual(basis.shape, (13, 4, 16, 15))

    def test_same_reference_shape_keeps_native_edges(self):
        """This test aims to verify that equivalent rectangular references keep native edge modes.

        Test ID: RSH11
        Given: A tuple current shape (8, 14) and a list reference shape [8, 14].
        When: Sum the first basis terms over bands.
        Expect: Unit coverage at every stored native frequency including Nyquist edges.
        Why: Representation differences must not accidentally activate transfer cutoffs.
        """
        basis = shearlet_basis((8, 14), reference_size=[8, 14], shears=(1, 2))
        torch.testing.assert_close(
            basis[:, 0].real.sum(0), torch.ones(8, 8), rtol=2e-6, atol=2e-6
        )


class RectangularConvolutionTests(unittest.TestCase):
    def test_band_identity_reconstructs_rectangular_fields(self):
        """This test aims to verify that ShearletConv2d reconstructs a rectangular identity multiplier.

        Test ID: RSH12
        Given: A two-channel rectangular field and unit first-term diagonal band weights.
        When: Convolve both even-width and odd-width fields.
        Expect: The output equals the supplied native field within FFT roundoff.
        Why: Both native axis sizes must reach irfft2 without padding or resampling.
        """
        for height, width in ((8, 14), (9, 7)):
            with self.subTest(shape=(height, width)):
                layer = ShearletConv2d(2, (height, width), shears=(1, 2))
                with torch.no_grad():
                    layer.weight.zero_()
                    layer.weight[:, 0] = torch.eye(2)
                values = torch.arange(2 * height * width, dtype=torch.float32)
                field = values.reshape(1, 2, height, width) / 17
                torch.testing.assert_close(layer(field), field, rtol=2e-6, atol=4e-6)

    def test_rectangular_input_gradient_matches_pointwise_mixer(self):
        """This test aims to verify that rectangular ShearletConv2d differentiates a known channel mixer.

        Test ID: RSH13
        Given: All first-term bands use the matrix [[2, -1], [0.5, 3]] on an 8x14 field.
        When: Backpropagate the squared output sum.
        Expect: Its input gradient matches the analytical pointwise matrix derivative.
        Why: Rectangular FFT shapes must preserve training gradients as well as predictions.
        """
        layer = ShearletConv2d(2, (8, 14), shears=(1, 2))
        matrix = torch.tensor([[2.0, -1.0], [0.5, 3.0]])
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[:, 0] = matrix
        field = torch.linspace(-1, 1, 224).reshape(1, 2, 8, 14).requires_grad_()
        prediction = layer(field)
        prediction.square().sum().backward()
        expected = torch.einsum("bihw,io->bohw", field.detach(), matrix)
        gradient = 2 * torch.einsum("bohw,io->bihw", expected, matrix)
        torch.testing.assert_close(field.grad, gradient, rtol=3e-6, atol=6e-6)

    def test_rectangular_checkpoint_round_trip(self):
        """This test aims to verify that rectangular ShearletConv2d checkpoints restore predictions.

        Test ID: RSH14
        Given: Equivalent tuple/list 8x14 layers with the same shear schedule.
        When: Load one layer's state into the other and predict the same field.
        Expect: Both predictions are exactly equal on CPU.
        Why: JSON list shapes and Python tuple shapes describe the same saved basis.
        """
        first = ShearletConv2d(2, (8, 14), shears=(1, 2))
        restored = ShearletConv2d(2, [8, 14], shears=[1, 2])
        restored.load_state_dict(first.state_dict())
        field = torch.linspace(-1, 1, 224).reshape(1, 2, 8, 14)
        torch.testing.assert_close(first(field), restored(field), rtol=0, atol=0)
        self.assertEqual(restored.get_extra_state()["reference_size"], (8, 14))

    def test_reference_width_mismatch_rejects_checkpoint(self):
        """This test aims to verify that ShearletConv2d rejects a checkpoint with a different reference width.

        Test ID: RSH15
        Given: Two 16x28 layers referencing 8x14 and 8x12 training grids.
        When: Load weights learned for the first reference into the second.
        Expect: RuntimeError identifies incompatible reference_size and shears.
        Why: Matching heights and parameter shapes do not imply matching reference statistics.
        """
        first = ShearletConv2d(2, (16, 28), reference_size=(8, 14), shears=(1, 2))
        other = ShearletConv2d(2, (16, 28), reference_size=(8, 12), shears=(1, 2))
        with self.assertRaisesRegex(RuntimeError, "reference_size and shears"):
            other.load_state_dict(first.state_dict())


if __name__ == "__main__":
    unittest.main()
