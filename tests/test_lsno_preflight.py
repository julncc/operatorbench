"""Check that LSNO rejects incompatible fixed grids during construction."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from operatorbench.models import LSNO


def small_model(grid_size, **parameters):
    """Construct a small LSNO with explicit compatible transport defaults."""
    options = {
        "core_width": 2,
        "core_layers": 1,
        "warp_flows": 1,
        "warp_width": 2,
        "warp_modes": 2,
        "warp_layers": 1,
        "warp_steps": 0,
    }
    options.update(parameters)
    return LSNO(1, 1, grid_size, **options)


class LSNOGridPreflightTests(unittest.TestCase):
    def test_default_modes_are_rejected_on_an_eight_by_eight_grid(self):
        """This test aims to verify that LSNO rejects its default eight modes on an eight-by-eight grid.

        Test ID: LGP01
        Given: An eight-by-eight grid and the default warp_modes value of eight;
        layer constructors deliberately fail if called.
        When: Construct LSNO without running a forward pass.
        Expect: ValueError identifies modes and the incompatible grid before layer allocation.
        Why: A model with two eight-row Fourier blocks cannot execute on eight rows.
        """
        with (
            patch(
                "operatorbench.models.lsno.StreamWarp",
                side_effect=AssertionError("warp allocation"),
            ),
            patch(
                "operatorbench.models.lsno._ShearletCore",
                side_effect=AssertionError("core allocation"),
            ),
            self.assertRaisesRegex(ValueError, "(?i)modes.*grid|grid.*modes"),
        ):
            LSNO(1, 1, 8, core_width=2, core_layers=1)

    def test_height_must_fit_both_fourier_blocks(self):
        """This test aims to verify that LSNO checks the independent Fourier height limit during construction.

        Test ID: LGP02
        Given: Four modes on a seven-by-twenty grid whose real-FFT width is sufficient.
        When: Construct LSNO.
        Expect: ValueError identifies modes before a model can be used.
        Why: Positive and negative row blocks each need four of the seven rows.
        """
        with self.assertRaisesRegex(ValueError, "modes"):
            small_model((7, 20), warp_modes=4)

    def test_even_and_odd_widths_must_fit_real_fft_columns(self):
        """This test aims to verify that LSNO checks the real-FFT width limit for even and odd widths.

        Test ID: LGP03
        Given: Four modes on twelve-by-four and twelve-by-five grids, each with three real-FFT columns.
        When: Construct each LSNO.
        Expect: Both constructions raise ValueError identifying modes.
        Why: Sufficient height must not conceal a missing Fourier column on either width parity.
        """
        for width in (4, 5):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "modes"):
                small_model((12, width), warp_modes=4)

    def test_exact_fourier_limits_accept_even_and_odd_widths(self):
        """This test aims to verify that LSNO executes at the exact Fourier mode limits.

        Test ID: LGP04
        Given: Four modes on eight-by-six and eight-by-seven grids, each with four real-FFT columns.
        When: Construct each model and predict a known nonconstant frame.
        Expect: All four modes remain configured and the zero-initialized model reproduces the frame.
        Why: Constructor checks must accept equality at both row-block and real-FFT column boundaries.
        """
        for width in (6, 7):
            with self.subTest(width=width):
                model = small_model((8, width), warp_modes=4)
                inputs = torch.linspace(-1, 1, 8 * width).reshape(1, 1, 8, width)
                with torch.no_grad():
                    prediction, _ = model(inputs)
                self.assertEqual(model.warp.modes, 4)
                torch.testing.assert_close(prediction, inputs, rtol=1e-5, atol=1e-6)

    def test_gaussian_height_radius_must_fit_current_grid(self):
        """This test aims to verify that LSNO rejects an oversized Gaussian height radius during construction.

        Test ID: LGP05
        Given: An eight-by-twenty grid and Gaussian sigmas three and one half, requiring radii nine and two.
        When: Construct LSNO.
        Expect: ValueError identifies sigma before any forward pass.
        Why: Circular padding cannot apply a height radius of nine to eight rows.
        """
        with self.assertRaisesRegex(ValueError, "sigma"):
            small_model((8, 20), warp_sigma=(3.0, 0.5))

    def test_gaussian_width_radius_must_fit_current_grid(self):
        """This test aims to verify that LSNO rejects an oversized Gaussian width radius during construction.

        Test ID: LGP06
        Given: A twenty-by-eight grid and Gaussian sigmas one half and three, requiring radii two and nine.
        When: Construct LSNO.
        Expect: ValueError identifies sigma before any forward pass.
        Why: Sufficient height must not conceal a circular-padding radius larger than the width.
        """
        with self.assertRaisesRegex(ValueError, "sigma"):
            small_model((20, 8), warp_sigma=(0.5, 3.0))

    def test_gaussian_radius_equal_to_each_axis_is_executable(self):
        """This test aims to verify that LSNO executes when each Gaussian radius equals its grid dimension.

        Test ID: LGP07
        Given: A six-by-nine grid with Gaussian sigmas two and three, requiring radii six and nine.
        When: Construct LSNO and predict a known nonconstant frame.
        Expect: Both sigmas remain unchanged and the zero-initialized model reproduces the frame.
        Why: Circular padding permits equality, so constructor checks must not reject valid boundary radii.
        """
        model = small_model((6, 9), warp_sigma=(2.0, 3.0))
        inputs = torch.linspace(-1, 1, 54).reshape(1, 1, 6, 9)
        with torch.no_grad():
            prediction, _ = model(inputs)
        self.assertEqual(model.warp.sigma, (2.0, 3.0))
        torch.testing.assert_close(prediction, inputs, rtol=1e-5, atol=1e-6)

    def test_downscaled_training_sigmas_are_validated_after_scaling(self):
        """This test aims to verify that LSNO accepts training-grid sigmas whose scaled radii fit the current grid.

        Test ID: LGP08
        Given: An eight-by-sixteen current grid, a thirty-two-by-thirty-two training grid and sigmas eight and six.
        When: Construct LSNO and run a prediction after per-axis sigma scaling.
        Expect: Effective sigmas are exactly two and three, and the known frame is reproduced.
        Why: Checking unscaled sigmas against the smaller current grid would reject a valid transfer.
        """
        model = small_model((8, 16), train_grid_size=(32, 32), warp_sigma=(8.0, 6.0))
        inputs = torch.linspace(-1, 1, 128).reshape(1, 1, 8, 16)
        with torch.no_grad():
            prediction, _ = model(inputs)
        self.assertEqual(model.warp.sigma, (2.0, 3.0))
        torch.testing.assert_close(prediction, inputs, rtol=1e-5, atol=1e-6)

    def test_upscaled_height_sigma_is_rejected_during_construction(self):
        """This test aims to verify that LSNO checks the effective height sigma after resolution scaling.

        Test ID: LGP09
        Given: A sixteen-by-twenty-four current grid, a four-by-twelve training grid and sigmas two and one.
        When: Construct LSNO with effective sigmas eight and two.
        Expect: ValueError identifies sigma because height radius twenty-four exceeds sixteen.
        Why: An unscaled sigma can fit even though its correctly transferred Gaussian cannot execute.
        """
        with self.assertRaisesRegex(ValueError, "sigma"):
            small_model((16, 24), train_grid_size=(4, 12), warp_sigma=(2.0, 1.0))

    def test_upscaled_width_sigma_is_rejected_during_construction(self):
        """This test aims to verify that LSNO checks the effective width sigma after resolution scaling.

        Test ID: LGP10
        Given: A twenty-four-by-sixteen current grid, a twelve-by-four training grid and sigmas one and two.
        When: Construct LSNO with effective sigmas two and eight.
        Expect: ValueError identifies sigma because width radius twenty-four exceeds sixteen.
        Why: Width scaling must be checked independently of the valid height radius.
        """
        with self.assertRaisesRegex(ValueError, "sigma"):
            small_model((24, 16), train_grid_size=(12, 4), warp_sigma=(1.0, 2.0))

    def test_auto_sigmas_preserve_current_grid_scaling(self):
        """This test aims to verify that LSNO preserves automatic per-axis smoothing scales.

        Test ID: LGP11
        Given: An eight-by-twenty current grid, a sixteen-by-eighty training grid and no explicit sigma.
        When: Construct LSNO.
        Expect: Effective sigmas remain exactly one eighth and five sixteenths.
        Why: Preflight must preserve the current-grid automatic sigma rule instead of clamping or rescaling it again.
        """
        model = small_model((8, 20), train_grid_size=(16, 80))
        self.assertEqual(model.warp.sigma, (0.125, 0.3125))

    def test_mode_types_keep_clear_integer_errors(self):
        """This test aims to verify that LSNO rejects noninteger warp mode declarations clearly.

        Test ID: LGP12
        Given: Warp modes declared as True, 2.0, a string or None.
        When: Construct LSNO for each declaration.
        Expect: TypeError identifies modes and the integer requirement.
        Why: Shape compatibility arithmetic must not mask the existing mode type contract.
        """
        for modes in (True, 2.0, "2", None):
            with (
                self.subTest(modes=modes),
                self.assertRaisesRegex(TypeError, "modes.*integer"),
            ):
                small_model(8, warp_modes=modes)

    def test_nonpositive_modes_keep_clear_range_errors(self):
        """This test aims to verify that LSNO rejects nonpositive warp mode counts clearly.

        Test ID: LGP13
        Given: Warp mode counts zero and negative one.
        When: Construct LSNO for each count.
        Expect: ValueError identifies modes and requires at least one.
        Why: The fixed-grid preflight must preserve the existing positive-mode contract.
        """
        for modes in (0, -1):
            with (
                self.subTest(modes=modes),
                self.assertRaisesRegex(ValueError, "modes.*at least 1"),
            ):
                small_model(8, warp_modes=modes)

    def test_modes_are_checked_against_current_grid_only(self):
        """This test aims to verify that LSNO permits modes that fit the current grid but not the training reference grid.

        Test ID: LGP14
        Given: Four warp modes on an eight-by-twelve current grid with a two-by-two training reference grid.
        When: Construct LSNO with automatic smoothing scales.
        Expect: Construction succeeds with all four warp modes unchanged.
        Why: Transport Fourier blocks execute on the current grid; the training reference sets shearlet and sigma conventions.
        """
        model = small_model((8, 12), train_grid_size=(2, 2), warp_modes=4)
        self.assertEqual(model.warp.modes, 4)
        self.assertEqual(model.grid_shape, (8, 12))

    def test_nonfinite_effective_sigma_has_a_configuration_error(self):
        """This test aims to verify that LSNO rejects sigma scaling that overflows.

        Test ID: LGP15
        Given: A finite sigma of 1e308 on a two-by-two current and training grid.
        When: Construct LSNO, whose sigma multiplication overflows before division.
        Expect: ValueError identifies the nonfinite effective warp_sigma.
        Why: Scalar scaling must fail clearly before Gaussian radius calculation or layer allocation.
        """
        with self.assertRaisesRegex(ValueError, "effective warp_sigma.*finite"):
            small_model(2, warp_modes=1, warp_sigma=1e308)

    def test_zero_effective_sigma_has_a_configuration_error(self):
        """This test aims to verify that LSNO rejects sigma scaling that underflows to zero.

        Test ID: LGP16
        Given: The smallest positive float sigma on a two-by-two current and eight-by-eight training grid.
        When: Construct LSNO, scaling sigma by one quarter.
        Expect: ValueError identifies the nonpositive effective warp_sigma.
        Why: A positive declared sigma can become zero numerically and invalidate Gaussian division.
        """
        with self.assertRaisesRegex(ValueError, "effective warp_sigma.*positive"):
            small_model(
                2,
                train_grid_size=8,
                warp_modes=1,
                warp_sigma=float.fromhex("0x0.0000000000001p-1022"),
            )

    def test_overflowing_gaussian_radius_has_a_configuration_error(self):
        """This test aims to verify that LSNO rejects an unrepresentable Gaussian radius clearly.

        Test ID: LGP17
        Given: A finite effective sigma of 8e307 on a two-by-two grid.
        When: Construct LSNO, multiplying the effective sigma by three for Gaussian support.
        Expect: ValueError identifies warp_sigma and its Gaussian radius instead of an OverflowError from ceil.
        Why: An oversized finite smoothing scale is an invalid configuration, including when its radius overflows.
        """
        with self.assertRaisesRegex(ValueError, "warp_sigma.*Gaussian radius"):
            small_model(2, warp_modes=1, warp_sigma=8e307)


if __name__ == "__main__":
    unittest.main()
