"""Check coordinate-aware cell quadrature and derivative boundary stencils."""

import unittest

import numpy as np

from operatorbench.inference.physical_grid import (
    coordinate_weights,
    derivative,
    integrate,
)


class PhysicalGridTests(unittest.TestCase):
    def test_cell_center_quadrature_keeps_full_endpoint_cell_areas(self):
        """This test aims to verify that coordinate_weights assigns every center its complete cell area.

        Test ID: PGRID01
        Given: Three x centers spaced two units and two y centers spaced three units.
        When: Compute area weights and integrate a constant field of value four.
        Expect: All six cells weigh six and the integral is 144.
        Why: Cell centers are not endpoint samples of a trapezoid quadrature.
        """
        x, y = np.array([1.0, 3.0, 5.0]), np.array([-2.0, 1.0])
        np.testing.assert_array_equal(coordinate_weights(x, y), np.full((3, 2), 6.0))
        self.assertEqual(integrate(np.full((3, 2), 4.0), x, y), 144.0)

    def test_descending_coordinates_preserve_batched_complex_integrals(self):
        """This test aims to verify that integrate uses positive areas for descending physical axes.

        Test ID: PGRID02
        Given: Reversed centers with six-unit cell areas and two constant complex-valued frames.
        When: Integrate the final x,y axes.
        Expect: The leading frame axis remains and both complex integrals have their analytical values.
        Why: Coordinate orientation must not reverse physical area or discard complex pressure information.
        """
        values = (
            np.ones((2, 3, 2), dtype=complex)
            * np.array([1 + 2j, 3 - 4j])[:, None, None]
        )
        np.testing.assert_array_equal(
            integrate(values, [5.0, 3.0, 1.0], [1.0, -2.0]), [36 + 72j, 108 - 144j]
        )

    def test_periodic_stencil_matches_a_physical_fourier_mode_on_both_orientations(
        self,
    ):
        """This test aims to verify that derivative applies the signed-spacing centered periodic stencil.

        Test ID: PGRID03
        Given: Eight centers spanning a periodic length four with a single sine mode.
        When: Differentiate either ascending or reversed samples along x.
        Expect: Cosine amplitudes equal sin(k*dx)/dx, the independent centered-stencil symbol.
        Why: Unit-index spacing and a reversed-coordinate sign error both give incorrect physical vorticity.
        """
        x = np.arange(8) * 0.5
        wave_number = np.pi / 2
        for coordinates in (x, x[::-1]):
            with self.subTest(descending=coordinates[0] > coordinates[-1]):
                values = np.sin(wave_number * coordinates)[:, None] * np.ones((1, 3))
                expected = (
                    np.cos(wave_number * coordinates)[:, None]
                    * np.sin(wave_number * 0.5)
                    / 0.5
                )
                np.testing.assert_allclose(
                    derivative(values, coordinates, 0, True),
                    np.repeat(expected, 3, axis=1),
                    atol=1e-14,
                )

    def test_two_cell_periodic_stencil_has_zero_nyquist_response(self):
        """This test aims to verify that a two-cell periodic derivative explicitly returns zero.

        Test ID: PGRID04
        Given: Two unequal periodic cell values.
        When: Apply the centered periodic derivative.
        Expect: Exactly zero because left and right neighbors coincide.
        Why: The tiny-grid convention must not silently substitute a nonperiodic derivative.
        """
        np.testing.assert_array_equal(
            derivative([2.0, -3.0], [0.0, 2.0], 0, True), [0.0, 0.0]
        )

    def test_nonperiodic_edges_differentiate_a_quadratic_without_wrapping(self):
        """This test aims to verify that nonperiodic derivative uses physical one-sided edge stencils.

        Test ID: PGRID05
        Given: A quadratic on four ascending or descending y centers.
        When: Differentiate y with periodic=False.
        Expect: The exact derivative 2*y at both boundaries and every interior center.
        Why: Wrapping an open y boundary would create a spurious shear and enstrophy spike.
        """
        for y in (np.array([-2.0, 0.0, 2.0, 4.0]), np.array([4.0, 2.0, 0.0, -2.0])):
            with self.subTest(descending=y[0] > y[-1]):
                values = np.repeat((y**2)[None, :], 3, axis=0)
                np.testing.assert_allclose(
                    derivative(values, y, -1, False),
                    np.repeat((2 * y)[None, :], 3, axis=0),
                )

    def test_two_cell_open_axis_uses_the_linear_edge_stencil(self):
        """This test aims to verify that a two-cell nonperiodic axis retains its linear slope.

        Test ID: PGRID06
        Given: Values of 3*y+2 at two y centers separated by four physical units.
        When: Differentiate without periodic wrapping.
        Expect: Both edge derivatives equal three.
        Why: Second-order edge stencils need three cells and cannot be used on the smallest supported grid.
        """
        np.testing.assert_array_equal(
            derivative([-4.0, 8.0], [-2.0, 2.0], 0, False), [3.0, 3.0]
        )

    def test_nonuniform_coordinates_are_rejected(self):
        """This test aims to verify that uniform-grid operators reject genuinely unequal cell spacing.

        Test ID: PGRID07
        Given: Finite monotone centers with spacings one and two.
        When: Request Cartesian cell weights.
        Expect: A uniform-spacing ValueError rather than a fabricated constant area.
        Why: Integrals and finite differences require an explicit shared discretization contract.
        """
        with self.assertRaisesRegex(ValueError, "uniform"):
            coordinate_weights([0.0, 1.0, 3.0], [0.0, 1.0])

    def test_repeated_or_reordered_coordinates_are_rejected(self):
        """This test aims to verify that physical operators require strictly monotone centers.

        Test ID: PGRID08
        Given: A duplicate center or a center sequence that reverses direction.
        When: Request Cartesian cell weights.
        Expect: A monotonicity ValueError.
        Why: Zero or ambiguous signed spacing does not define a physical derivative axis.
        """
        for x in ([0.0, 0.0, 1.0], [0.0, 2.0, 1.0]):
            with self.subTest(x=x), self.assertRaisesRegex(ValueError, "monotone"):
                coordinate_weights(x, [0.0, 1.0])

    def test_nonfinite_coordinates_are_rejected(self):
        """This test aims to verify that physical grid weights refuse nonfinite positions.

        Test ID: PGRID09
        Given: A coordinate vector containing NaN or infinity.
        When: Request cell areas.
        Expect: A finite-coordinate ValueError.
        Why: Unknown physical locations cannot produce meaningful integral measures.
        """
        for invalid in (np.nan, np.inf):
            with (
                self.subTest(value=invalid),
                self.assertRaisesRegex(ValueError, "finite"),
            ):
                coordinate_weights([0.0, invalid], [0.0, 1.0])

    def test_integral_rejects_a_mismatched_spatial_shape(self):
        """This test aims to verify that integrate matches its final axes to physical coordinates.

        Test ID: PGRID10
        Given: A 2x3 field and coordinate vectors declaring a 3x2 grid.
        When: Integrate the field.
        Expect: A coordinate-size ValueError instead of broadcasting or transposing silently.
        Why: Native x/y identity must remain explicit on rectangular meshes.
        """
        with self.assertRaisesRegex(ValueError, "coordinate sizes"):
            integrate(np.ones((2, 3)), [0.0, 1.0, 2.0], [0.0, 1.0])

    def test_native_float32_roundoff_does_not_reject_uniform_centers(self):
        """This test aims to verify that stored float32 coordinate roundoff preserves a uniform-grid declaration.

        Test ID: PGRID11
        Given: 384 nominally equally spaced centers stored as float32.
        When: Compute Cartesian weights using their supplied precision.
        Expect: Finite positive equal areas consistent with the declared endpoint span.
        Why: Native single-precision coordinate rounding is not a scientifically nonuniform mesh.
        """
        x = np.linspace(-1, 1, 384, dtype=np.float32)
        weights = coordinate_weights(x, [0.0, 2.0])
        np.testing.assert_allclose(weights, 4 / 383, rtol=1e-12)

    def test_grid_operations_leave_caller_arrays_unchanged(self):
        """This test aims to verify that derivative and integrate never mutate caller-owned fields or coordinates.

        Test ID: PGRID12
        Given: Read-only field and coordinate arrays with saved byte copies.
        When: Evaluate a derivative and integral.
        Expect: Operations succeed and every input remains byte-identical.
        Why: Evaluation must not alter observations reused by another model or seed.
        """
        x, y = np.arange(3.0), np.arange(4.0)
        values = x[:, None] + y[None, :] ** 2
        before = [array.tobytes() for array in (values, x, y)]
        for array in (values, x, y):
            array.flags.writeable = False
        derivative(values, y, -1, False)
        integrate(values, x, y)
        self.assertEqual([array.tobytes() for array in (values, x, y)], before)

    def test_coordinate_vectors_require_at_least_two_cell_centers(self):
        """This test aims to verify that physical cell quadrature refuses an undetermined axis spacing.

        Test ID: PGRID13
        Given: A single spatial center without a declared cell width.
        When: Request Cartesian area weights.
        Expect: A minimum-coordinate-count ValueError.
        Why: One location alone cannot determine a physical cell area.
        """
        with self.assertRaisesRegex(ValueError, "at least two"):
            coordinate_weights([0.0], [0.0, 1.0])

    def test_nonfinite_field_values_are_rejected(self):
        """This test aims to verify that integrate refuses nonfinite spatial field values.

        Test ID: PGRID14
        Given: A correctly shaped field containing infinity.
        When: Integrate the field.
        Expect: A finite-array ValueError.
        Why: A numerical failure must propagate instead of yielding an apparently valid physical integral.
        """
        values = np.ones((2, 2))
        values[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            integrate(values, [0.0, 1.0], [0.0, 1.0])

    def test_derivative_requires_matching_coordinate_count(self):
        """This test aims to verify that derivative matches its selected axis to its coordinate vector.

        Test ID: PGRID15
        Given: A three-cell field axis with only two coordinates.
        When: Differentiate along that axis.
        Expect: A coordinate-count ValueError.
        Why: A physical spacing cannot be applied to a different declared mesh silently.
        """
        with self.assertRaisesRegex(ValueError, "coordinate count"):
            derivative(np.ones((3, 2)), [0.0, 1.0], 0, True)
