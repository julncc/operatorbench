"""Check acoustic measurements against analytic complex pressure fields."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from operatorbench.data.trajectories import Channel
from operatorbench.inference.acoustic_metrics import evaluate_acoustic


def acoustic_trajectory():
    """Make three fluid cell centers with analytic unit-frequency rotation."""
    times = np.array([0.0, 0.2, 0.5])
    amplitude = np.array([[1.0, 2.0], [1000.0, 3.0]])
    phase = np.array([[np.pi + 0.1, -0.2], [0.0, 1.2]])
    pressure = amplitude[None] * np.exp(1j * phase[None] - 1j * times[:, None, None])
    values = np.stack((pressure.real, pressure.imag), axis=-1)
    trajectory = SimpleNamespace(
        values=values,
        targets=values[1:],
        history=1,
        times=times,
        x=np.array([1.0, 3.0]),
        y=np.array([-2.0, 1.0]),
        coordinate_units={"time": "s", "x": "m", "y": "m"},
        channels=(
            Channel("pressure_re", None, "Pa"),
            Channel("pressure_im", None, "Pa"),
        ),
        static_values=np.array([[[1.0], [1.0]], [[0.0], [1.0]]]),
        static_channels=(Channel("mask", None, None),),
        provenance={"scalars": {"omega": {"values": 1.0}}},
    )
    return trajectory


def complex_values(trajectory):
    return trajectory.targets[..., 0] + 1j * trajectory.targets[..., 1]


def packed(pressure):
    return np.stack((pressure.real, pressure.imag), axis=-1)


class AcousticMetricTests(unittest.TestCase):
    def test_amplitude_error_retains_spatial_discrepancies(self):
        """This test aims to verify that amplitude error compares spatial amplitudes before averaging.

        Test ID: ACOU01
        Given: Three fluid amplitudes [1,2,3] and predictions [3,2,1] with equal spatial RMS.
        When: Evaluate amplitude measurements.
        Expect: Both RMS values are sqrt(14/3), while amplitude RMS error is sqrt(8/3) Pa.
        Why: Comparing only aggregate RMS amplitudes would hide incorrect spatial structure.
        """
        trajectory = acoustic_trajectory()
        pressure = complex_values(trajectory)
        pressure[:, 0, 0] *= 3
        pressure[:, 1, 1] /= 3
        result = evaluate_acoustic(trajectory, packed(pressure), ["amplitude"], {})[
            "amplitude"
        ]
        np.testing.assert_allclose(result["prediction"], np.sqrt(14 / 3))
        np.testing.assert_allclose(result["reference"], np.sqrt(14 / 3))
        np.testing.assert_allclose(result["error"], np.sqrt(8 / 3))
        self.assertEqual(result["error_unit"], "Pa")

    def test_phase_uses_reference_amplitude_weighted_wrapped_angles(self):
        """This test aims to verify that phase errors wrap at pi and weight by reference amplitude squared.

        Test ID: ACOU02
        Given: Fluid amplitudes [1,2,3] and phase differences [0.2,0.3,-0.5], crossing the phase branch cut.
        When: Evaluate wrapped phase RMS error.
        Expect: sqrt((0.04+4*0.09+9*0.25)/14) radians and a zero reference diagnostic.
        Why: Unwrapped angles and unweighted phase averages give different scientific measurements.
        """
        trajectory = acoustic_trajectory()
        shifts = np.array([[0.2, 0.3], [2.0, -0.5]])
        prediction = packed(complex_values(trajectory) * np.exp(1j * shifts))
        result = evaluate_acoustic(trajectory, prediction, ["phase"], {})["phase"]
        expected = np.sqrt((0.04 + 4 * 0.09 + 9 * 0.25) / 14)
        np.testing.assert_allclose(result["prediction"], expected)
        np.testing.assert_allclose(result["reference"], 0)
        np.testing.assert_allclose(result["error"], expected)
        self.assertEqual(result["error_unit"], "rad")

    def test_phase_floor_selects_reference_support_in_native_units(self):
        """This test aims to verify that a fixed phase amplitude floor selects reference support.

        Test ID: ACOU03
        Given: Reference amplitudes [1,2,3], phase errors [0.2,0.3,-0.5], and a floor of 2.5 Pa.
        When: Evaluate the phase diagnostic.
        Expect: Only amplitude three contributes, yielding 0.5 radians.
        Why: Undefined or low-amplitude reference phases require an explicit fixed support threshold.
        """
        trajectory = acoustic_trajectory()
        shifts = np.array([[0.2, 0.3], [2.0, -0.5]])
        prediction = packed(complex_values(trajectory) * np.exp(1j * shifts))
        result = evaluate_acoustic(
            trajectory, prediction, ["phase"], {"phase_amplitude_floor": 2.5}
        )
        np.testing.assert_allclose(result["phase"]["error"], 0.5)

    def test_harmonic_residual_anchors_to_observed_pressure_and_fixed_scale(self):
        """This test aims to verify that harmonic residuals use the observed anchor and fixed reference RMS.

        Test ID: ACOU04
        Given: Analytic exp(-it) fields at irregular times and forecasts twice the reference amplitude.
        When: Evaluate harmonic residuals starting from the final observed frame.
        Expect: The first normalized residual and error are one; subsequent residuals vanish.
        Why: Rescaling by predicted amplitude or omitting the observed anchor would conceal the first-step violation.
        """
        trajectory = acoustic_trajectory()
        result = evaluate_acoustic(
            trajectory, 2 * trajectory.targets, ["harmonic"], {}
        )["harmonic"]
        np.testing.assert_allclose(result["prediction"], [1, 0], atol=2e-15)
        np.testing.assert_allclose(result["reference"], [0, 0], atol=2e-15)
        np.testing.assert_allclose(result["error"], [1, 0], atol=2e-15)
        self.assertEqual(result["error_unit"], "dimensionless")

    def test_harmonic_reference_baseline_is_measured(self):
        """This test aims to verify that harmonic diagnostics retain reference discretization residuals.

        Test ID: ACOU05
        Given: The last reference frame is scaled by 1.1 and predictions equal those supplied references.
        When: Evaluate normalized harmonic residuals.
        Expect: Prediction and reference residuals both reach 0.1, with zero residual error.
        Why: A nonzero numerical reference baseline must not be mislabeled as a model-only physical violation.
        """
        trajectory = acoustic_trajectory()
        trajectory.values[-1] *= 1.1
        result = evaluate_acoustic(
            trajectory, trajectory.targets.copy(), ["harmonic"], {}
        )["harmonic"]
        np.testing.assert_allclose(result["prediction"], [0, 0.1], atol=2e-15)
        np.testing.assert_allclose(result["reference"], [0, 0.1], atol=2e-15)
        np.testing.assert_array_equal(result["error"], [0, 0])

    def test_pressure_power_integrates_only_fluid_cell_areas(self):
        """This test aims to verify that pressure power uses the physical masked cell-center quadrature.

        Test ID: ACOU06
        Given: Three fluid amplitudes [1,2,3], cell area six square meters, and doubled forecasts.
        When: Integrate squared pressure amplitudes.
        Expect: Reference 84, prediction 336, and absolute error 252 Pa squared times square meters.
        Why: Including the solid sentinel or treating coordinates as endpoint nodes changes the integral.
        """
        trajectory = acoustic_trajectory()
        result = evaluate_acoustic(
            trajectory, 2 * trajectory.targets, ["pressure_power"], {}
        )["pressure_power"]
        np.testing.assert_allclose(result["reference"], 84)
        np.testing.assert_allclose(result["prediction"], 336)
        np.testing.assert_allclose(result["error"], 252)
        self.assertEqual(result["error_unit"], result["unit"])
        self.assertIn("proxy", result["label"])

    def test_solid_nonfinite_values_do_not_enter_measurements(self):
        """This test aims to verify that nonfinite solid values are excluded by the exact fluid mask.

        Test ID: ACOU07
        Given: NaN reference and infinite predicted pressure inside the solid cell only.
        When: Evaluate every supported acoustic diagnostic.
        Expect: Every fluid measurement is finite and all prediction errors vanish.
        Why: A viewport contains nonphysical solid samples that must not contaminate fluid diagnostics.
        """
        trajectory = acoustic_trajectory()
        trajectory.values[:, 1, 0] = np.nan
        prediction = trajectory.targets.copy()
        prediction[:, 1, 0] = np.inf
        results = evaluate_acoustic(
            trajectory,
            prediction,
            ["amplitude", "phase", "harmonic", "pressure_power"],
            {},
        )
        for result in results.values():
            for key in ("prediction", "reference", "error"):
                self.assertEqual(result[key].dtype, np.float64)
                self.assertTrue(np.isfinite(result[key]).all())
            np.testing.assert_allclose(result["error"], 0, atol=2e-15)

    def test_pressure_channels_are_selected_by_exact_field_name(self):
        """This test aims to verify that acoustic components follow field descriptors instead of channel order.

        Test ID: ACOU08
        Given: Pressure imaginary and real channels are swapped in values and matching descriptors.
        When: Evaluate amplitudes against a reordered exact forecast.
        Expect: The same sqrt(14/3) reference RMS and zero error.
        Why: An experiment's field ordering must not redefine the real and imaginary pressure components.
        """
        trajectory = acoustic_trajectory()
        trajectory.values = trajectory.values[..., ::-1]
        trajectory.targets = trajectory.values[1:]
        trajectory.channels = trajectory.channels[::-1]
        result = evaluate_acoustic(
            trajectory, trajectory.targets.copy(), ["amplitude"], {}
        )["amplitude"]
        np.testing.assert_allclose(result["reference"], np.sqrt(14 / 3))
        np.testing.assert_array_equal(result["error"], [0, 0])

    def test_fluid_mask_polarity_is_explicit(self):
        """This test aims to verify that fluid_mask_value controls which exact binary value is fluid.

        Test ID: ACOU09
        Given: A zero-valued cell has pressure amplitude 1000 and all one-valued cells have smaller amplitudes.
        When: Request amplitude with fluid_mask_value zero.
        Expect: A reference RMS of 1000 and zero forecast error.
        Why: Mask polarity must be declared rather than inferred from pressure magnitudes.
        """
        trajectory = acoustic_trajectory()
        result = evaluate_acoustic(
            trajectory,
            trajectory.targets.copy(),
            ["amplitude"],
            {"fluid_mask_value": 0},
        )
        np.testing.assert_allclose(result["amplitude"]["reference"], 1000)
        np.testing.assert_array_equal(result["amplitude"]["error"], [0, 0])

    def test_zero_fields_have_defined_amplitude_and_power_measurements(self):
        """This test aims to verify that absolute amplitude and pressure-power errors remain defined at zero.

        Test ID: ACOU10
        Given: Zero reference pressure and forecasts of unit real pressure over three fluid cells.
        When: Evaluate amplitude and power measurements.
        Expect: Amplitude error one Pa and pressure-power error 18, without a reference division.
        Why: Relative normalizations must not fabricate finite ratios for zero physical references.
        """
        trajectory = acoustic_trajectory()
        trajectory.values[:] = 0
        prediction = np.zeros_like(trajectory.targets)
        prediction[..., 0] = 1
        result = evaluate_acoustic(
            trajectory, prediction, ["amplitude", "pressure_power"], {}
        )
        np.testing.assert_array_equal(result["amplitude"]["reference"], [0, 0])
        np.testing.assert_array_equal(result["amplitude"]["error"], [1, 1])
        np.testing.assert_array_equal(result["pressure_power"]["error"], [18, 18])

    def test_phase_rejects_zero_predicted_pressure_on_reference_support(self):
        """This test aims to verify that zero forecasts cannot obtain a phase score through missing support.

        Test ID: ACOU11
        Given: Nonzero reference amplitudes and a forecast zero at one valid fluid cell.
        When: Evaluate wrapped phase error.
        Expect: A useful ValueError identifying zero predicted pressure.
        Why: Dropping predicted zeros or interpreting angle zero as a phase would reward an undefined prediction.
        """
        trajectory = acoustic_trajectory()
        prediction = trajectory.targets.copy()
        prediction[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "predicted pressure is zero"):
            evaluate_acoustic(trajectory, prediction, ["phase"], {})

    def test_phase_rejects_empty_reference_support(self):
        """This test aims to verify that phase diagnostics require a defined reference phase support.

        Test ID: ACOU12
        Given: The fixed amplitude floor exceeds every reference fluid amplitude.
        When: Evaluate phase error.
        Expect: A ValueError identifies the absence of reference amplitude above the floor.
        Why: An empty phase comparison cannot be reported as perfect prediction.
        """
        trajectory = acoustic_trajectory()
        with self.assertRaisesRegex(ValueError, "no reference amplitude"):
            evaluate_acoustic(
                trajectory, trajectory.targets, ["phase"], {"phase_amplitude_floor": 4}
            )

    def test_harmonic_rejects_zero_observed_normalization(self):
        """This test aims to verify that normalized harmonic residuals require nonzero observed pressure.

        Test ID: ACOU13
        Given: A zero observed anchor with nonzero later reference pressure.
        When: Evaluate harmonic diagnostics.
        Expect: A ValueError identifies the undefined observed RMS normalization.
        Why: Normalization must not use a model-dependent amplitude or an arbitrary hidden epsilon.
        """
        trajectory = acoustic_trajectory()
        trajectory.values[0] = 0
        with self.assertRaisesRegex(ValueError, "zero observed fluid RMS"):
            evaluate_acoustic(trajectory, trajectory.targets, ["harmonic"], {})

    def test_harmonic_omega_override_is_explicit(self):
        """This test aims to verify that an explicit frequency supports records without omega metadata.

        Test ID: ACOU14
        Given: Analytic unit-frequency pressure with an empty scalar provenance mapping.
        When: Evaluate harmonic residuals with omega one supplied explicitly.
        Expect: Exact forecasts have zero residual within floating-point precision.
        Why: Frequency must come from declared metadata or options rather than being fitted to predictions.
        """
        trajectory = acoustic_trajectory()
        trajectory.provenance = {"scalars": {}}
        result = evaluate_acoustic(
            trajectory, trajectory.targets, ["harmonic"], {"omega": 1.0}
        )
        np.testing.assert_allclose(result["harmonic"]["prediction"], 0, atol=2e-15)

    def test_harmonic_requires_declared_frequency(self):
        """This test aims to verify that harmonic diagnostics do not infer missing emission frequency.

        Test ID: ACOU15
        Given: Pressure data with neither omega provenance nor an explicit frequency override.
        When: Request harmonic residuals.
        Expect: A ValueError names the missing omega declaration.
        Why: Inferring frequency from a model forecast would hide temporal prediction errors.
        """
        trajectory = acoustic_trajectory()
        trajectory.provenance = {}
        with self.assertRaisesRegex(ValueError, "require omega"):
            evaluate_acoustic(trajectory, trajectory.targets, ["harmonic"], {})

    def test_harmonic_requires_finite_positive_frequency(self):
        """This test aims to verify that emission frequency is finite and positive.

        Test ID: ACOU16
        Given: Zero, negative, infinite or NaN omega overrides.
        When: Request harmonic residuals.
        Expect: A ValueError rejects each frequency before producing a diagnostic.
        Why: The declared rotating complex-pressure convention requires a valid positive frequency.
        """
        trajectory = acoustic_trajectory()
        for omega in (0, -1, np.inf, np.nan):
            with self.subTest(omega=omega):
                with self.assertRaisesRegex(ValueError, "omega.*finite and positive"):
                    evaluate_acoustic(
                        trajectory, trajectory.targets, ["harmonic"], {"omega": omega}
                    )

    def test_harmonic_requires_increasing_physical_times(self):
        """This test aims to verify that harmonic rotation uses strictly increasing physical observations.

        Test ID: ACOU17
        Given: The final physical time precedes the previous observation.
        When: Evaluate a harmonic residual.
        Expect: A ValueError identifies nonincreasing time coordinates.
        Why: Forecast frame indices cannot replace invalid physical phase increments.
        """
        trajectory = acoustic_trajectory()
        trajectory.times[-1] = 0.1
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            evaluate_acoustic(trajectory, trajectory.targets, ["harmonic"], {})

    def test_rejects_nonfinite_fluid_pressure(self):
        """This test aims to verify that finite-value validation applies to declared fluid pressure.

        Test ID: ACOU18
        Given: A NaN forecast component at a fluid location.
        When: Evaluate amplitude measurements.
        Expect: A ValueError identifies predicted pressure on fluid cells.
        Why: Masked physical diagnostics cannot accept invalid values within their own integration domain.
        """
        trajectory = acoustic_trajectory()
        prediction = trajectory.targets.copy()
        prediction[0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "predicted pressure.*finite on fluid"):
            evaluate_acoustic(trajectory, prediction, ["amplitude"], {})

    def test_rejects_missing_exact_mask_field(self):
        """This test aims to verify that acoustic geometry is selected by its declared scalar mask name.

        Test ID: ACOU19
        Given: An otherwise valid static channel named geometry instead of mask.
        When: Request an acoustic metric.
        Expect: A ValueError requires exactly one scalar field named mask.
        Why: Silently guessing a static channel could integrate an entirely wrong domain.
        """
        trajectory = acoustic_trajectory()
        trajectory.static_channels = (Channel("geometry", None, None),)
        with self.assertRaisesRegex(ValueError, "field named 'mask'"):
            evaluate_acoustic(trajectory, trajectory.targets, ["amplitude"], {})

    def test_rejects_nonbinary_geometry(self):
        """This test aims to verify that fluid masks use exact binary geometry values.

        Test ID: ACOU20
        Given: A mask value of 0.5 at one viewport location.
        When: Evaluate an acoustic measurement.
        Expect: A ValueError identifies the nonbinary mask.
        Why: A geometric mask must not be silently thresholded into different boundary membership.
        """
        trajectory = acoustic_trajectory()
        trajectory.static_values[0, 0, 0] = 0.5
        with self.assertRaisesRegex(ValueError, "binary"):
            evaluate_acoustic(trajectory, trajectory.targets, ["amplitude"], {})

    def test_rejects_mismatched_pressure_units(self):
        """This test aims to verify that complex pressure components share the same physical unit.

        Test ID: ACOU21
        Given: Real pressure in Pa and imaginary pressure in bar.
        When: Combine the components for an acoustic diagnostic.
        Expect: A ValueError requires matching units.
        Why: Adding unlike component units would produce a physically meaningless complex pressure.
        """
        trajectory = acoustic_trajectory()
        trajectory.channels = (
            trajectory.channels[0],
            replace(trajectory.channels[1], unit="bar"),
        )
        with self.assertRaisesRegex(ValueError, "matching units"):
            evaluate_acoustic(trajectory, trajectory.targets, ["amplitude"], {})

    def test_rejects_unsupported_acoustic_metric(self):
        """This test aims to verify that unimplemented acoustic diagnostics are never silently skipped.

        Test ID: ACOU22
        Given: A requested acoustic_flux diagnostic without verified geometry and source handling.
        When: Evaluate the selected metrics.
        Expect: A ValueError lists supported acoustic selections.
        Why: A missing conservation diagnostic must not be mistaken for a completed physical evaluation.
        """
        trajectory = acoustic_trajectory()
        with self.assertRaisesRegex(ValueError, "distinct selections"):
            evaluate_acoustic(trajectory, trajectory.targets, ["acoustic_flux"], {})

    def test_rejects_unimplemented_acoustic_options(self):
        """This test aims to verify that unsupported geometry options do not imply a flux implementation.

        Test ID: ACOU23
        Given: A source_position option outside the supported basic acoustic option set.
        When: Evaluate pressure amplitude.
        Expect: A ValueError names the unsupported option.
        Why: Ignoring an option silently would misrepresent the scope of the computed physical diagnostics.
        """
        trajectory = acoustic_trajectory()
        with self.assertRaisesRegex(ValueError, "unsupported.*source_position"):
            evaluate_acoustic(
                trajectory,
                trajectory.targets,
                ["amplitude"],
                {"source_position": [0, 0]},
            )

    def test_empty_metric_selection_performs_no_physical_evaluation(self):
        """This test aims to verify that an explicit empty metric selection returns no measurements.

        Test ID: ACOU24
        Given: No selected acoustic diagnostic and no trajectory to inspect.
        When: Evaluate the empty selection.
        Expect: An empty result without reading trajectory attributes.
        Why: Disabling optional physical metrics must not introduce new source requirements or computation.
        """
        self.assertEqual(evaluate_acoustic(None, None, [], {}), {})


if __name__ == "__main__":
    unittest.main()
