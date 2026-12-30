"""Check the two Cartesian phase terms in the shared SNO low-pass filter."""

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from operatorbench.layers import ShearletConv2d, shearlet_basis


def wave_phase(shape, kx, ky):
    """Phase of a periodic plane wave sampled at the grid points."""
    height, width = shape
    x = torch.arange(width, dtype=torch.float32) / width
    y = torch.arange(height, dtype=torch.float32) / height
    return (2 * math.pi * (kx * x + ky * y[:, None]))[None, None]


class LowpassPhaseTests(unittest.TestCase):
    def test_quarter_cycle_shift_on_either_axis(self):
        """An imaginary gain of -i turns a cosine into a sine on the chosen axis."""
        shape = (16, 16)
        phase_x = wave_phase(shape, 1, 0)
        phase_y = wave_phase(shape, 0, 1)
        field = phase_x.cos() + phase_y.cos()
        layer = ShearletConv2d(1, shape)
        for slot, phase in ((2, phase_y), (3, phase_x)):
            with self.subTest(slot=slot), torch.no_grad():
                layer.weight.zero_()
                layer.weight[0, slot] = -2
                torch.testing.assert_close(
                    layer(field), phase.sin(), rtol=0, atol=1e-6
                )

    def test_each_rotated_training_pair_updates_its_own_coefficient(self):
        """Regressing a quarter-cycle translation gives equal gradients under rotation."""
        shape = (16, 16)
        layer = ShearletConv2d(1, shape)
        with torch.no_grad():
            layer.weight.zero_()
        for kx, ky in ((1, 0), (0, 1)):
            with self.subTest(kx=kx, ky=ky):
                phase = wave_phase(shape, kx, ky)
                layer.zero_grad()
                loss = (layer(phase.cos()) - phase.sin()).square().mean()
                loss.backward()
                expected = torch.tensor([ky / 2, kx / 2])
                torch.testing.assert_close(
                    layer.weight.grad[0, 2:4, 0, 0], expected, rtol=0, atol=1e-6
                )

    def test_oblique_wave_on_reference_and_finer_rectangular_grids(self):
        """The components follow a signed wavevector and carry across grid sizes."""
        reference_shape = (12, 16)
        base = ShearletConv2d(1, reference_shape, shears=(1,))
        fine = ShearletConv2d(1, (24, 32), reference_size=reference_shape, shears=(1,))
        with torch.no_grad():
            base.weight.zero_()
            base.weight[0, 2] = 3
            base.weight[0, 3] = 1
            fine.load_state_dict(base.state_dict())
            for layer in (base, fine):
                for ky in (-1, 1):
                    with self.subTest(shape=layer.shape, ky=ky):
                        phase = wave_phase(layer.shape, 1, ky)
                        # Both diagonal first harmonics have low-pass power 1/2.
                        gain = 0.5 * (1 + 3 * ky) / (1 + math.sqrt(2))
                        torch.testing.assert_close(
                            layer(phase.cos()), -gain * phase.sin(), rtol=0, atol=1e-6
                        )

    def test_each_odd_term_vanishes_on_its_own_even_nyquist_line(self):
        """A full-band window exposes the self-conjugate Nyquist frequencies."""
        height, width = 8, 12
        y_term, x_term = shearlet_basis((height, width), shears=())[0, 2:4]
        self.assertEqual(torch.count_nonzero(y_term[height // 2]).item(), 0)
        self.assertEqual(torch.count_nonzero(x_term[:, width // 2]).item(), 0)
        self.assertAlmostEqual(
            y_term[1, width // 2].imag.item(), 1 / (1 + math.hypot(width // 2, 1))
        )
        self.assertAlmostEqual(
            x_term[height // 2, 1].imag.item(), 1 / (1 + math.hypot(1, height // 2))
        )

    def test_each_odd_term_retains_the_largest_frequency_on_an_odd_grid(self):
        """Odd-length axes have distinct positive and negative extrema."""
        height, width = 9, 13
        y_term, x_term = shearlet_basis((height, width), shears=())[0, 2:4]
        ky, kx = height // 2, width // 2
        for sign in (-1, 1):
            self.assertAlmostEqual(y_term[sign * ky, 0].imag.item(), sign * ky / (1 + ky))
        self.assertAlmostEqual(x_term[0, kx].imag.item(), kx / (1 + kx))


if __name__ == "__main__":
    unittest.main()
