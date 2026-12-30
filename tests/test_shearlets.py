"""Check shearlet windows and basis terms against analytic and reference values."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "lsno-bench-github" / "lsno-bench")
)

from lsno_bench import lsno_v2 as reference
from operatorbench.layers import default_shears, shearlet_basis, shearlet_windows


def assert_reference_terms(actual, expected):
    """Check every term shared with the original shearlet construction."""
    torch.testing.assert_close(actual[:, :2], expected[:, :2], rtol=0, atol=0)
    torch.testing.assert_close(actual[1:, 2:], expected[1:, 2:], rtol=0, atol=0)


class ShearletWindowsTests(unittest.TestCase):
    def test_default_schedule_on_small_grid(self):
        """This test aims to verify that default_shears selects the six-scale schedule at size 128.

        Test ID: SH01
        Given: A reference size of 128.
        When: Request its default shear schedule.
        Expect: The schedule is (1, 1, 2, 2, 4, 4).
        Why: The training grid must choose the intended directional bands.
        """
        self.assertEqual(default_shears(128), (1, 1, 2, 2, 4, 4))

    def test_default_schedule_on_large_grid(self):
        """This test aims to verify that default_shears adds a scale above size 128.

        Test ID: SH02
        Given: A reference size of 129.
        When: Request its default shear schedule.
        Expect: The schedule is (1, 1, 2, 2, 4, 4, 8).
        Why: Larger training grids use the additional high-frequency directions.
        """
        self.assertEqual(default_shears(129), (1, 1, 2, 2, 4, 4, 8))

    def test_default_shape_keeps_every_candidate_band(self):
        """This test aims to verify that shearlet_windows retains all candidate bands.

        Test ID: SH03
        Given: An 8x8 grid with the default six-scale schedule.
        When: Construct its windows.
        Expect: The shape is (57, 8, 5), including bands with no sampled power.
        Why: Band positions must remain stable across resolutions and model weights.
        """
        self.assertEqual(shearlet_windows(8).shape, (57, 8, 5))

    def test_custom_schedule_controls_band_count(self):
        """This test aims to verify that shearlet_windows uses the supplied shear schedule.

        Test ID: SH04
        Given: A 16x16 grid with shear counts [1, 2].
        When: Construct the windows.
        Expect: There are 1 + 4*(1 + 2) = 13 bands.
        Why: Each scale must contribute the requested directions in a predictable order.
        """
        self.assertEqual(shearlet_windows(16, [1, 2]).shape, (13, 16, 9))

    def test_windows_match_reference_values(self):
        """This test aims to verify that shearlet_windows matches the reference windows.

        Test ID: SH05
        Given: Size 8 with the default schedule and size 16 with shears (1, 2).
        When: Construct each bank in both implementations.
        Expect: The ordered window tensors are exactly equal in CPU float32.
        Why: The same frequency windows are required for reference model comparisons.
        """
        for size, shears in ((8, default_shears(8)), (16, (1, 2))):
            with self.subTest(size=size):
                torch.testing.assert_close(
                    shearlet_windows(size, shears),
                    reference.shearlet_bank(size, shears),
                    rtol=0,
                    atol=0,
                )

    def test_windows_cover_frequency_grid(self):
        """This test aims to verify that shearlet_windows has unit squared coverage.

        Test ID: SH06
        Given: The default 64x64 shearlet bank.
        When: Sum the squared windows at each Fourier frequency.
        Expect: Each sum is one within float32 roundoff.
        Why: Frequencies should not be lost or amplified by the window normalization.
        """
        windows = shearlet_windows(64)
        torch.testing.assert_close(
            windows.square().sum(0), torch.ones(64, 33), rtol=2e-6, atol=2e-6
        )

    def test_zero_frequency_belongs_to_lowpass(self):
        """This test aims to verify that shearlet_windows assigns zero frequency to the lowpass.

        Test ID: SH07
        Given: The default 16x16 shearlet bank.
        When: Inspect the zero-frequency entries.
        Expect: The lowpass equals one and every directional band equals zero.
        Why: Constant fields should have an explicit low-frequency representation.
        """
        windows = shearlet_windows(16)
        expected = torch.zeros(57)
        expected[0] = 1
        torch.testing.assert_close(windows[:, 0, 0], expected, rtol=0, atol=0)

    def test_empty_schedule_is_full_band(self):
        """This test aims to verify that shearlet_windows supports an empty shear schedule.

        Test ID: SH08
        Given: An 8x8 grid and no directional scales.
        When: Construct the windows.
        Expect: One window equals one at every Fourier frequency.
        Why: An explicit zero-scale schedule must remain well defined.
        """
        torch.testing.assert_close(
            shearlet_windows(8, ()), torch.ones(1, 8, 5), rtol=0, atol=0
        )

    def test_windows_do_not_consume_random_numbers(self):
        """This test aims to verify that shearlet_windows leaves the PyTorch RNG unchanged.

        Test ID: SH09
        Given: A saved CPU random state before constructing a 16x16 bank.
        When: Construct the windows.
        Expect: The random state is unchanged.
        Why: Fixed basis construction must not alter later model initialization.
        """
        before = torch.random.get_rng_state()
        shearlet_windows(16)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))

    def test_size_requires_python_integer(self):
        """This test aims to verify that shearlet_windows rejects noninteger sizes.

        Test ID: SH10
        Given: Size True, 8.0, '8' or None.
        When: Construct the windows.
        Expect: TypeError identifies size.
        Why: A grid size must not rely on implicit conversion.
        """
        for size in (True, 8.0, "8", None):
            with self.subTest(size=size), self.assertRaisesRegex(TypeError, "size"):
                shearlet_windows(size)

    def test_size_requires_at_least_two_points(self):
        """This test aims to verify that shearlet_windows rejects grids smaller than two.

        Test ID: SH11
        Given: Size minus one, zero or one.
        When: Construct the windows.
        Expect: ValueError identifies the minimum size.
        Why: The supported construction needs a nontrivial square frequency grid.
        """
        for size in (-1, 0, 1):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, "at least 2"),
            ):
                shearlet_windows(size)

    def test_shears_require_ordered_sequence(self):
        """This test aims to verify that shearlet_windows rejects unordered or scalar shear schedules.

        Test ID: SH12
        Given: A scalar, string or set as shears.
        When: Construct the windows.
        Expect: TypeError requires a tuple or list.
        Why: Scale order is part of the basis and weight layout.
        """
        for shears in (2, "2", {1, 2}):
            with (
                self.subTest(shears=shears),
                self.assertRaisesRegex(TypeError, "shears"),
            ):
                shearlet_windows(8, shears)

    def test_each_shear_count_is_positive_integer(self):
        """This test aims to verify that shearlet_windows rejects invalid directional counts.

        Test ID: SH13
        Given: A schedule containing True, 1.5, zero or minus one.
        When: Construct the windows.
        Expect: TypeError or ValueError identifies shears.
        Why: Each scale needs an explicit positive number of directions.
        """
        for count in (True, 1.5, 0, -1):
            with (
                self.subTest(count=count),
                self.assertRaisesRegex((TypeError, ValueError), "shears"),
            ):
                shearlet_windows(8, [1, count])

    def test_shear_schedule_is_not_mutated(self):
        """This test aims to verify that shearlet_windows does not modify the supplied schedule.

        Test ID: SH14
        Given: A caller-owned list [1, 2].
        When: Construct its 16x16 windows.
        Expect: The original list remains [1, 2].
        Why: Reusing a configuration should not depend on earlier construction calls.
        """
        shears = [1, 2]
        shearlet_windows(16, shears)
        self.assertEqual(shears, [1, 2])


class ShearletBasisTests(unittest.TestCase):
    def test_reference_grid_matches_reference_basis(self):
        """This test aims to verify that shearlet_basis matches the reference on the training grid.

        Test ID: SH15
        Given: The default 64x64 training grid and its reference shearlet basis.
        When: Construct both bases.
        Expect: Every complex term matches exactly in CPU float32.
        Why: Learned SNO weights must act on the same reference frequency features.
        """
        shears = default_shears(64)
        expected = reference.band_basis_ref(64, shears, 64, limit=False)
        assert_reference_terms(shearlet_basis(64), expected)

    def test_finer_grid_matches_reference_basis(self):
        """This test aims to verify that shearlet_basis matches the reference when transferring to a finer grid.

        Test ID: SH16
        Given: A 64x64 reference grid and a 128x128 evaluation grid.
        When: Construct both transferred bases.
        Expect: Every complex term matches exactly in CPU float32.
        Why: Resolution transfer must use the training-grid statistics and frequency cutoff.
        """
        expected = reference.band_basis_ref(128, default_shears(64), 64, limit=True)
        assert_reference_terms(shearlet_basis(128, reference_size=64), expected)

    def test_odd_grid_matches_reference_basis(self):
        """This test aims to verify that shearlet_basis matches the reference on an odd training grid.

        Test ID: SH17
        Given: A 15x15 reference grid and the default shear schedule.
        When: Compare bases after applying the reference model's nonfinite cleanup.
        Expect: Every complex term matches exactly in CPU float32.
        Why: The rFFT's final dimension must be interpreted correctly for odd grids.
        """
        expected = reference.band_basis_ref(15, default_shears(15), 15, limit=False)
        expected = torch.complex(
            torch.nan_to_num(expected.real), torch.nan_to_num(expected.imag)
        )
        assert_reference_terms(shearlet_basis(15), expected)

    def test_empty_reference_bands_are_finite_and_keep_positions(self):
        """This test aims to verify that shearlet_basis handles empty sampled reference bands.

        Test ID: SH18
        Given: An 8x8 grid where the default schedule contains empty windows.
        When: Build the basis and inspect those windows' corresponding terms.
        Expect: All terms are finite, the 57 band positions remain, and empty bands have zero terms.
        Why: Undefined band statistics must not introduce NaNs or change weight indexing.
        """
        windows = shearlet_windows(8)
        empty = windows.flatten(1).square().sum(1) == 0
        self.assertTrue(empty.any())
        basis = shearlet_basis(8)
        self.assertEqual(basis.shape, (57, 4, 8, 5))
        self.assertTrue(torch.isfinite(basis).all())
        torch.testing.assert_close(
            basis[empty], torch.zeros_like(basis[empty]), rtol=0, atol=0
        )

    def test_first_basis_term_is_squared_window(self):
        """This test aims to verify that shearlet_basis uses squared windows as its first term.

        Test ID: SH19
        Given: A 16x16 grid with shear schedule (1, 2).
        When: Compare each band's first term to the corresponding squared window.
        Expect: They are equal at every frequency.
        Why: The main channel mixer is weighted by the power of each shearlet window.
        """
        windows = shearlet_windows(16, (1, 2))
        torch.testing.assert_close(
            shearlet_basis(16, shears=(1, 2))[:, 0].real,
            windows.square(),
            rtol=0,
            atol=0,
        )

    def test_power_radial_and_angular_terms_are_real(self):
        """Check the real terms of the low-pass and directional bands.

        Test ID: SH20
        Given: A 16x16 default basis.
        When: Inspect the power, radial and directional-band angular terms.
        Expect: Every component is zero.
        Why: Window, radial and angular features are real spectral multipliers.
        """
        basis = shearlet_basis(16)
        for terms in (basis[:, :2], basis[1:, 2]):
            torch.testing.assert_close(
                terms.imag, torch.zeros_like(terms.imag), rtol=0, atol=0
            )

    def test_fourth_term_is_imaginary(self):
        """This test aims to verify that shearlet_basis constructs a purely imaginary fourth term.

        Test ID: SH21
        Given: A 16x16 default basis.
        When: Inspect the real component of its fourth term.
        Expect: Every component is zero.
        Why: The direction-sensitive term is multiplied by the imaginary unit.
        """
        basis = shearlet_basis(16)
        torch.testing.assert_close(
            basis[:, 3].real, torch.zeros_like(basis[:, 3].real), rtol=0, atol=0
        )

    def test_finer_grid_drops_reference_nyquist_and_above(self):
        """This test aims to verify that shearlet_basis applies the strict reference-grid cutoff.

        Test ID: SH22
        Given: An 8x8 reference grid and a 16x16 evaluation grid.
        When: Inspect frequencies with |ky| >= 4 or kx >= 4.
        Expect: All basis terms at those frequencies are zero.
        Why: Untrained fine-grid modes and reference Nyquist lines must not enter the transferred layer.
        """
        basis = shearlet_basis(16, reference_size=8)
        ky = torch.fft.fftfreq(16, d=1 / 16)
        kx = torch.fft.rfftfreq(16, d=1 / 16)
        mask = (ky[:, None].abs() >= 4) | (kx[None, :] >= 4)
        torch.testing.assert_close(
            basis[:, :, mask], torch.zeros_like(basis[:, :, mask]), rtol=0, atol=0
        )

    def test_finer_grid_keeps_reference_schedule(self):
        """This test aims to verify that shearlet_basis selects default shears from the reference grid.

        Test ID: SH23
        Given: A 64x64 reference grid and a 130x130 evaluation grid.
        When: Build the basis without specifying shears.
        Expect: It has 57 bands from the six-scale reference schedule.
        Why: Evaluation resolution must not change the model's band count.
        """
        self.assertEqual(shearlet_basis(130, reference_size=64).shape[0], 57)

    def test_basis_does_not_consume_random_numbers(self):
        """This test aims to verify that shearlet_basis leaves the PyTorch RNG unchanged.

        Test ID: SH24
        Given: A saved CPU random state before constructing a 16x16 basis.
        When: Construct the basis.
        Expect: The random state is unchanged.
        Why: Model initialization must not depend on fixed basis construction.
        """
        before = torch.random.get_rng_state()
        shearlet_basis(16)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))

    def test_basis_has_fixed_cpu_precision(self):
        """This test aims to verify that shearlet_basis returns complex64 CPU tensors.

        Test ID: SH25
        Given: An 8x8 reference grid.
        When: Construct its basis.
        Expect: The result is a CPU complex64 tensor.
        Why: The supported float32 model needs a consistent fixed spectral basis.
        """
        basis = shearlet_basis(8)
        self.assertEqual(basis.dtype, torch.complex64)
        self.assertEqual(basis.device.type, "cpu")

    def test_invalid_reference_size_is_rejected(self):
        """This test aims to verify that shearlet_basis validates the reference size.

        Test ID: SH26
        Given: A reference size of True, 8.0, zero or one.
        When: Construct a basis on an 8x8 grid.
        Expect: TypeError or ValueError identifies reference_size.
        Why: Training-grid statistics require an explicit supported grid size.
        """
        for size in (True, 8.0, 0, 1):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex((TypeError, ValueError), "reference_size"),
            ):
                shearlet_basis(8, reference_size=size)

    def test_custom_schedule_matches_reference(self):
        """This test aims to verify that shearlet_basis uses the supplied directional schedule.

        Test ID: SH27
        Given: A 16x16 training grid and the custom schedule (1, 2).
        When: Compare bases after the reference model's nonfinite cleanup.
        Expect: Every complex term matches exactly in CPU float32.
        Why: Explicit shear settings must produce the intended reference basis.
        """
        shears = (1, 2)
        expected = reference.band_basis_ref(16, shears, 16, limit=False)
        expected = torch.complex(
            torch.nan_to_num(expected.real), torch.nan_to_num(expected.imag)
        )
        assert_reference_terms(shearlet_basis(16, shears=shears), expected)

    def test_coarser_grid_matches_reference(self):
        """This test aims to verify that shearlet_basis matches the reference on a coarser grid.

        Test ID: SH28
        Given: A 32x32 training grid and a 16x16 evaluation grid.
        When: Compare the transferred bases after reference nonfinite cleanup.
        Expect: Every complex term matches exactly in CPU float32.
        Why: A different grid must use the reference cutoff and training-grid statistics.
        """
        expected = reference.band_basis_ref(16, default_shears(32), 32, limit=True)
        expected = torch.complex(
            torch.nan_to_num(expected.real), torch.nan_to_num(expected.imag)
        )
        assert_reference_terms(shearlet_basis(16, reference_size=32), expected)

    def test_global_default_dtype_does_not_change_basis(self):
        """This test aims to verify that shearlet_basis is independent of the default float dtype.

        Test ID: SH29
        Given: A basis constructed with the float32 default and then with the float64 default.
        When: Compare the two bases.
        Expect: The complex64 tensors are exactly equal.
        Why: An unrelated global default must not change the model's fixed spectral features.
        """
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            first = shearlet_basis(8)
            torch.set_default_dtype(torch.float64)
            second = shearlet_basis(8)
        finally:
            torch.set_default_dtype(original_dtype)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_each_basis_owns_its_storage(self):
        """This test aims to verify that shearlet_basis returns independent storage.

        Test ID: SH30
        Given: Two bases constructed from the same 8x8 grid.
        When: Change the zero-frequency value in the first basis.
        Expect: The corresponding value in the second basis remains one.
        Why: One caller must not change another model's frequency features.
        """
        first = shearlet_basis(8)
        second = shearlet_basis(8)
        first[0, 0, 0, 0] = 0
        self.assertEqual(second[0, 0, 0, 0].item(), 1 + 0j)


if __name__ == "__main__":
    unittest.main()
