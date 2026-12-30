"""Check plotted shearlet frequencies and basis values."""

from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from operatorbench.layers import shearlet_basis, shearlet_windows
from operatorbench.visualization import (
    plot_shearlet_construction,
    plot_shearlet_scale,
    plot_shearlet_tiling,
)


def displayed(values):
    """Put the vertical frequencies in the same order as the figure."""
    return torch.fft.fftshift(values, dim=-2).numpy()


class ScalePlotTests(unittest.TestCase):
    def test_shows_selected_directional_windows(self):
        """This test aims to verify that plot_shearlet_scale displays the selected directional windows.

        Test ID: SV01
        Given: A 16x16 grid and shear schedule (1, 2).
        When: Plot scale two.
        Expect: Eight panels contain bands 5 through 12 in their constructed order.
        Why: A scale plot should expose the actual directions without reordering them.
        """
        fig, axes = plot_shearlet_scale(16, scale=2, shears=(1, 2))
        self.addCleanup(plt.close, fig)
        windows = shearlet_windows(16, (1, 2))
        self.assertEqual(len(axes), 8)
        for axis, index in zip(axes, range(5, 13)):
            with self.subTest(band=index):
                np.testing.assert_array_equal(
                    axis.images[0].get_array(), displayed(windows[index])
                )
                self.assertIn(f"band {index}", axis.get_title())

    def test_shows_lowpass(self):
        """This test aims to verify that plot_shearlet_scale displays the lowpass at scale zero.

        Test ID: SV02
        Given: An 8x8 grid and an empty shear schedule.
        When: Plot scale zero.
        Expect: One panel contains the full-band window and identifies band zero.
        Why: The lowpass must be inspectable even without directional scales.
        """
        fig, axes = plot_shearlet_scale(8, scale=0, shears=())
        self.addCleanup(plt.close, fig)
        self.assertEqual(len(axes), 1)
        np.testing.assert_array_equal(axes[0].images[0].get_array(), np.ones((8, 5)))
        self.assertIn("band 0", axes[0].get_title())

    def test_reference_grid_selects_default_schedule(self):
        """This test aims to verify that plot_shearlet_scale uses the reference grid's default schedule.

        Test ID: SV03
        Given: A 130x130 evaluation grid and a 64x64 reference grid.
        When: Plot scale six.
        Expect: The 16 panels display bands 41 through 56.
        Why: A larger evaluation grid must not introduce new training-scale directions.
        """
        fig, axes = plot_shearlet_scale(130, scale=6, reference_size=64)
        self.addCleanup(plt.close, fig)
        self.assertEqual(len(axes), 16)
        self.assertIn("band 41", axes[0].get_title())
        self.assertIn("band 56", axes[-1].get_title())

    def test_frequency_axes_match_even_grid(self):
        """This test aims to verify that plot_shearlet_scale labels the even-grid frequency coordinates.

        Test ID: SV04
        Given: An 8x8 grid.
        When: Inspect a plotted window's image extent.
        Expect: Pixel centers cover kx=0..4 and ky=-4..3.
        Why: The rFFT stores nonnegative kx and the shifted y-axis includes its Nyquist frequency.
        """
        fig, axes = plot_shearlet_scale(8, scale=0)
        self.addCleanup(plt.close, fig)
        self.assertEqual(tuple(axes[0].images[0].get_extent()), (-0.5, 4.5, -4.5, 3.5))

    def test_frequency_axes_match_odd_grid(self):
        """This test aims to verify that plot_shearlet_scale labels the odd-grid frequency coordinates.

        Test ID: SV05
        Given: A 9x9 grid.
        When: Inspect a plotted window's image extent.
        Expect: Pixel centers cover kx=0..4 and ky=-4..4.
        Why: Odd grids have no unpaired Nyquist frequency.
        """
        fig, axes = plot_shearlet_scale(9, scale=0)
        self.addCleanup(plt.close, fig)
        self.assertEqual(tuple(axes[0].images[0].get_extent()), (-0.5, 4.5, -4.5, 4.5))

    def test_invalid_scale_is_rejected(self):
        """This test aims to verify that plot_shearlet_scale rejects an absent scale.

        Test ID: SV06
        Given: Two directional scales and a request for scale three or minus one.
        When: Plot each request.
        Expect: ValueError reports the allowed scale range.
        Why: A misspelled scale must not display a different part of the bank.
        """
        for scale in (-1, 3):
            with (
                self.subTest(scale=scale),
                self.assertRaisesRegex(ValueError, "scale must be between"),
            ):
                plot_shearlet_scale(8, scale=scale, shears=(1, 2))

    def test_scale_requires_integer(self):
        """This test aims to verify that plot_shearlet_scale rejects noninteger scale indices.

        Test ID: SV07
        Given: Scale True, 1.5 or '1'.
        When: Plot each request.
        Expect: TypeError requires an integer scale.
        Why: Scale selection must not rely on implicit conversion.
        """
        for scale in (True, 1.5, "1"):
            with (
                self.subTest(scale=scale),
                self.assertRaisesRegex(TypeError, "scale must be an integer"),
            ):
                plot_shearlet_scale(8, scale=scale)

    def test_empty_subplot_slots_are_removed(self):
        """This test aims to verify that plot_shearlet_scale removes unused plot slots.

        Test ID: SV08
        Given: The four directional windows of a scale with one shear.
        When: Create the figure.
        Expect: The figure contains four image axes and one shared colorbar axis.
        Why: Empty panels make the number of directions harder to read.
        """
        fig, axes = plot_shearlet_scale(8, scale=1, shears=(1,))
        self.addCleanup(plt.close, fig)
        self.assertEqual(len(axes), 4)
        self.assertEqual(len(fig.axes), 5)

    def test_reference_size_is_validated_with_explicit_shears(self):
        """This test aims to verify that plot_shearlet_scale validates a supplied reference size.

        Test ID: SV09
        Given: An explicit shear schedule and reference_size=1.
        When: Create a scale plot.
        Expect: ValueError identifies the invalid reference size.
        Why: Explicit shears must not make an invalid training grid appear valid.
        """
        with self.assertRaisesRegex(ValueError, "reference_size"):
            plot_shearlet_scale(8, scale=1, reference_size=1, shears=(1,))


class ConstructionPlotTests(unittest.TestCase):
    def test_all_window_coverage_uses_window_values(self):
        """This test aims to verify that plot_shearlet_construction displays summed squared window coverage.

        Test ID: SV10
        Given: A 16x16 grid and shear schedule (1, 2).
        When: Inspect the first construction panel.
        Expect: Its pixels equal the shifted sum of all squared windows.
        Why: Coverage must come from the constructed windows rather than an assumed constant.
        """
        fig, axes = plot_shearlet_construction(16, band=6, shears=(1, 2))
        self.addCleanup(plt.close, fig)
        expected = shearlet_windows(16, (1, 2)).square().sum(0)
        np.testing.assert_array_equal(
            axes[0].images[0].get_array(), displayed(expected)
        )

    def test_scale_coverage_uses_only_selected_scale(self):
        """This test aims to verify that plot_shearlet_construction displays coverage for the selected scale.

        Test ID: SV11
        Given: A 16x16 grid, shear schedule (1, 2) and band six on scale two.
        When: Inspect the second construction panel.
        Expect: Its pixels equal the shifted sum of squared windows 5 through 12.
        Why: Scale coverage should not include the lowpass or other radial levels.
        """
        fig, axes = plot_shearlet_construction(16, band=6, shears=(1, 2))
        self.addCleanup(plt.close, fig)
        windows = shearlet_windows(16, (1, 2))
        np.testing.assert_array_equal(
            axes[1].images[0].get_array(), displayed(windows[5:13].square().sum(0))
        )

    def test_selected_window_is_shown(self):
        """This test aims to verify that plot_shearlet_construction displays the requested window.

        Test ID: SV12
        Given: A 16x16 grid, shear schedule (1, 2) and band six.
        When: Inspect the third construction panel.
        Expect: Its pixels equal the shifted sixth window.
        Why: Users must see the window that feeds the displayed basis terms.
        """
        fig, axes = plot_shearlet_construction(16, band=6, shears=(1, 2))
        self.addCleanup(plt.close, fig)
        np.testing.assert_array_equal(
            axes[2].images[0].get_array(), displayed(shearlet_windows(16, (1, 2))[6])
        )

    def test_basis_panels_show_actual_terms(self):
        """This test aims to verify that plot_shearlet_construction displays all four basis terms.

        Test ID: SV13
        Given: A 16x16 grid, shear schedule (1, 2) and a low-pass or directional band.
        When: Inspect the four basis panels.
        Expect: The low-pass shows both imaginary phase terms and the directional band shows its angular and phase terms.
        Why: A visualization must display the actual model features and preserve their signs.
        """
        for band in (0, 6):
            with self.subTest(band=band):
                fig, axes = plot_shearlet_construction(16, band=band, shears=(1, 2))
                self.addCleanup(plt.close, fig)
                basis = shearlet_basis(16, shears=(1, 2))[band]
                third = basis[2].imag if band == 0 else basis[2].real
                for axis, term in zip(axes[3:], (basis[0].real, basis[1].real, third, basis[3].imag)):
                    np.testing.assert_array_equal(axis.images[0].get_array(), displayed(term))
                if band == 0:
                    self.assertIn("vertical phase", axes[5].get_title().lower())
                    self.assertIn("horizontal phase", axes[6].get_title().lower())

    def test_transfer_panels_use_reference_cutoff(self):
        """This test aims to verify that plot_shearlet_construction displays the transferred basis.

        Test ID: SV14
        Given: A 16x16 grid, 8x8 reference, and band zero.
        When: Inspect the first basis panel.
        Expect: Its pixels equal the transferred basis, including the reference-frequency cutoff.
        Why: A resolution-transfer plot must not silently display the untruncated training basis.
        """
        fig, axes = plot_shearlet_construction(16, band=0, reference_size=8)
        self.addCleanup(plt.close, fig)
        expected = shearlet_basis(16, reference_size=8)[0, 0].real
        np.testing.assert_array_equal(
            axes[3].images[0].get_array(), displayed(expected)
        )
        self.assertIn("include any transfer cutoff", fig._suptitle.get_text())

    def test_signed_panels_use_symmetric_limits(self):
        """This test aims to verify that plot_shearlet_construction uses symmetric signed color limits.

        Test ID: SV15
        Given: A 64x64 grid and band 18.
        When: Inspect the radial, angular and imaginary panels' color limits.
        Expect: Each range has equal negative and positive magnitude around zero.
        Why: A diverging scale must not visually favor one sign.
        """
        fig, axes = plot_shearlet_construction(64, band=18)
        self.addCleanup(plt.close, fig)
        for axis in axes[4:]:
            with self.subTest(title=axis.get_title()):
                lower, upper = axis.images[0].get_clim()
                self.assertEqual(lower, -upper)

    def test_empty_band_still_plots(self):
        """This test aims to verify that plot_shearlet_construction can show an empty sampled band.

        Test ID: SV16
        Given: A default 8x8 bank and a band with no sampled values.
        When: Plot that band.
        Expect: The requested window and all basis images are finite and zero.
        Why: Empty bands should remain inspectable rather than causing invalid color limits.
        """
        windows = shearlet_windows(8)
        band = int((windows.flatten(1).abs().sum(1) == 0).nonzero()[0].item())
        fig, axes = plot_shearlet_construction(8, band=band)
        self.addCleanup(plt.close, fig)
        for axis in axes[2:]:
            with self.subTest(title=axis.get_title()):
                values = axis.images[0].get_array()
                self.assertTrue(np.isfinite(values).all())
                self.assertFalse(np.any(values))

    def test_invalid_band_is_rejected(self):
        """This test aims to verify that plot_shearlet_construction rejects absent band indices.

        Test ID: SV17
        Given: An 8x8 default bank and band -1 or 57.
        When: Plot each request.
        Expect: ValueError reports the allowed band range.
        Why: An invalid index must not silently select another window.
        """
        for band in (-1, 57):
            with (
                self.subTest(band=band),
                self.assertRaisesRegex(ValueError, "band must be between"),
            ):
                plot_shearlet_construction(8, band=band)

    def test_band_requires_integer(self):
        """This test aims to verify that plot_shearlet_construction rejects noninteger band indices.

        Test ID: SV18
        Given: Band True, 1.5 or '1'.
        When: Plot each request.
        Expect: TypeError requires an integer band.
        Why: Band identity must not depend on implicit conversion.
        """
        for band in (True, 1.5, "1"):
            with (
                self.subTest(band=band),
                self.assertRaisesRegex(TypeError, "band must be an integer"),
            ):
                plot_shearlet_construction(8, band=band)

    def test_figures_are_not_shown_implicitly(self):
        """This test aims to verify that plot_shearlet_construction does not show the figure itself.

        Test ID: SV19
        Given: A plotting environment where pyplot.show is observed.
        When: Construct a shearlet figure.
        Expect: pyplot.show is not called.
        Why: Notebook and script callers should control when figures are displayed.
        """
        with patch.object(plt, "show") as show:
            fig, _ = plot_shearlet_construction(8)
        self.addCleanup(plt.close, fig)
        show.assert_not_called()

    def test_figure_can_be_saved(self):
        """This test aims to verify that the construction figure can be saved as PNG.

        Test ID: SV20
        Given: A shearlet construction figure and an in-memory output stream.
        When: Save the figure as PNG.
        Expect: The stream begins with the PNG signature.
        Why: Notebook users need an exportable figure without implicit filesystem writes.
        """
        fig, _ = plot_shearlet_construction(8)
        self.addCleanup(plt.close, fig)
        output = BytesIO()
        fig.savefig(output, format="png")
        self.assertTrue(output.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_plot_does_not_consume_torch_rng(self):
        """This test aims to verify that plot_shearlet_construction preserves the PyTorch random state.

        Test ID: SV21
        Given: A saved random state before plotting a fixed basis.
        When: Construct the figure.
        Expect: The PyTorch random state is unchanged.
        Why: Inspecting the construction must not alter later model initialization.
        """
        before = torch.random.get_rng_state()
        fig, _ = plot_shearlet_construction(8)
        self.addCleanup(plt.close, fig)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))


def full_plane_winners(size, reference_size=None, shears=None):
    """Read each full-plane pixel from its corresponding stored frequency."""
    power = shearlet_basis(size, reference_size=reference_size, shears=shears)[
        :, 0
    ].real.numpy()
    frequencies = range(-(size // 2), (size - 1) // 2 + 1)
    winners = np.full((size, size), -1)
    for row, ky in enumerate(frequencies):
        for col, kx in enumerate(frequencies):
            if kx >= 0 or (size % 2 == 0 and kx == -size // 2):
                values = power[:, ky % size, abs(kx)]
            else:
                values = power[:, (-ky) % size, -kx]
            if values.max() > 0:
                winners[row, col] = values.argmax()
    return winners


class TilingPlotTests(unittest.TestCase):
    def test_highlight_uses_actual_full_plane_band(self):
        """This test aims to verify that the highlighted pixels belong to the selected dominant band.

        Test ID: SV22
        Given: An even or odd grid and band three of a two-scale shearlet bank.
        When: Plot the full-plane tiling with that band highlighted.
        Expect: Blue pixels match the band with the largest actual basis power, including reflected frequencies.
        Why: The full-plane image should show the constructed band rather than an imagined wedge.
        """
        for size in (16, 17):
            with self.subTest(size=size):
                fig, axes = plot_shearlet_tiling(size, band=3, shears=(1, 2))
                self.addCleanup(plt.close, fig)
                expected = full_plane_winners(size, shears=(1, 2)) == 3
                self.assertTrue(expected.any())
                np.testing.assert_array_equal(
                    axes[1].images[0].get_array() == 2, expected
                )

    def test_cones_classify_frequency_directions(self):
        """This test aims to verify that the cone panel classifies dominant lowpass and directional frequencies.

        Test ID: SV23
        Given: A 16x16 grid with two directional scales.
        When: Inspect the lowpass and cone panel.
        Expect: The origin is lowpass, horizontal frequencies are in the horizontal cone, and vertical frequencies are in the vertical cone.
        Why: The cone diagram must identify the frequency directions used by the window construction.
        """
        fig, axes = plot_shearlet_tiling(16, shears=(1, 2))
        self.addCleanup(plt.close, fig)
        image = axes[0].images[0].get_array()
        self.assertEqual(image[8, 8], 1)
        self.assertEqual(image[8, 11], 2)
        self.assertEqual(image[11, 8], 3)

    def test_transfer_cutoff_is_visible(self):
        """This test aims to verify that the tiling excludes frequencies outside the transferred basis.

        Test ID: SV24
        Given: A 16x16 grid and an 8x8 reference grid.
        When: Plot the transferred tiling.
        Expect: Pixels without any retained basis power are marked as uncovered.
        Why: A higher-resolution plot must not imply that discarded frequencies are used by the model.
        """
        fig, axes = plot_shearlet_tiling(16, reference_size=8)
        self.addCleanup(plt.close, fig)
        expected = full_plane_winners(16, reference_size=8) == -1
        self.assertTrue(expected.any())
        np.testing.assert_array_equal(axes[1].images[0].get_array() == 0, expected)

    def test_frequency_axes_cover_full_even_and_odd_grids(self):
        """This test aims to verify that the diagram labels the full frequency grid.

        Test ID: SV25
        Given: An even grid and an odd grid.
        When: Inspect the image extents.
        Expect: Pixel centers run from negative to positive FFT frequencies on both axes.
        Why: Full-plane geometry must place each frequency at its correct coordinate.
        """
        for size, edge in ((8, (-4.5, 3.5)), (9, (-4.5, 4.5))):
            with self.subTest(size=size):
                fig, axes = plot_shearlet_tiling(size)
                self.addCleanup(plt.close, fig)
                self.assertEqual(tuple(axes[1].images[0].get_extent()), (*edge, *edge))

    def test_invalid_band_is_rejected(self):
        """This test aims to verify that the diagram rejects band indices outside the bank.

        Test ID: SV26
        Given: A four-band directional scale and a band index beyond its range.
        When: Request a tiling with that band highlighted.
        Expect: ValueError identifies the valid range.
        Why: An invalid band must not produce a misleading highlight.
        """
        with self.assertRaisesRegex(ValueError, "band must be between"):
            plot_shearlet_tiling(8, band=5, shears=(1,))

    def test_noninteger_band_is_rejected(self):
        """This test aims to verify that the diagram rejects a noninteger band.

        Test ID: SV27
        Given: A band index specified as True or 1.5.
        When: Request a tiling with that band highlighted.
        Expect: TypeError requires an integer or None.
        Why: A band must be selected explicitly without implicit conversions.
        """
        for band in (True, 1.5):
            with (
                self.subTest(band=band),
                self.assertRaisesRegex(TypeError, "band must be an integer"),
            ):
                plot_shearlet_tiling(8, band=band)

    def test_figure_can_be_saved(self):
        """This test aims to verify that the full-plane diagram can be saved as PNG.

        Test ID: SV28
        Given: A shearlet tiling figure and an in-memory output stream.
        When: Save the figure as PNG.
        Expect: The output starts with the PNG signature.
        Why: Users need to export the diagram from a notebook or script.
        """
        fig, _ = plot_shearlet_tiling(16)
        self.addCleanup(plt.close, fig)
        output = BytesIO()
        fig.savefig(output, format="png")
        self.assertTrue(output.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_boundaries_follow_changes_in_dominant_band(self):
        """This test aims to verify that the tiling draws a boundary between different dominant bands.

        Test ID: SV29
        Given: A 16x16 grid with two directional scales.
        When: Compare the drawn boundary segments with neighboring dominant bands.
        Expect: The number of segments equals the number of horizontal and vertical changes in band.
        Why: The figure must draw a boundary for each change in the computed tiling.
        """
        fig, axes = plot_shearlet_tiling(16, shears=(1, 2))
        self.addCleanup(plt.close, fig)
        winners = full_plane_winners(16, shears=(1, 2))
        expected_count = np.count_nonzero(winners[:, 1:] != winners[:, :-1])
        expected_count += np.count_nonzero(winners[1:, :] != winners[:-1, :])
        lines = next(
            item for item in axes[1].collections if isinstance(item, LineCollection)
        )
        self.assertGreater(expected_count, 0)
        self.assertEqual(len(lines.get_segments()), expected_count)

    def test_empty_band_is_identified(self):
        """This test aims to verify that the tiling identifies a band without dominant frequencies.

        Test ID: SV30
        Given: A default 8x8 bank with an empty sampled band.
        When: Request that band in the tiling.
        Expect: The plot title reports that it has no dominant pixels.
        Why: An absent highlight must not look like a plotting error.
        """
        windows = shearlet_windows(8)
        band = int((windows.flatten(1).abs().sum(1) == 0).nonzero()[0].item())
        fig, axes = plot_shearlet_tiling(8, band=band)
        self.addCleanup(plt.close, fig)
        self.assertIn("no dominant pixels", axes[1].get_title())


if __name__ == "__main__":
    unittest.main()
