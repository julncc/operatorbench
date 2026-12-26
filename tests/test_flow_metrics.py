"""Check physical flow observables against independent manufactured fields."""

from types import SimpleNamespace
import unittest

import numpy as np

from operatorbench.data.trajectories import Channel
from operatorbench.inference.flow_metrics import evaluate_flow


def flow_trajectory(values, *, x=None, y=None, times=None, history=1, channels=None):
    """Describe explicit field arrays without coupling expected answers to an HDF5 reader."""
    values = np.asarray(values, dtype=np.float64)
    x = np.arange(values.shape[1], dtype=float) if x is None else np.asarray(x)
    y = np.arange(values.shape[2], dtype=float) if y is None else np.asarray(y)
    if channels is None:
        channels = (
            Channel("density", None, None),
            Channel("pressure", None, None),
            Channel("velocity", "x", None),
            Channel("velocity", "y", None),
        )
    return SimpleNamespace(
        values=values,
        context=values[:history],
        targets=values[history:],
        x=x,
        y=y,
        times=(
            np.arange(len(values), dtype=float) if times is None else np.asarray(times)
        ),
        history=history,
        channels=tuple(channels),
    )


def constant_flow(*, frames=3, nx=3, ny=3, density=2.0, pressure=6.0, vx=3.0, vy=4.0):
    """Provide constant manufactured states with independently chosen primitive values."""
    return np.broadcast_to([density, pressure, vx, vy], (frames, nx, ny, 4)).copy()


class FlowMetricTests(unittest.TestCase):
    def test_mass_integral_uses_physical_cell_area(self):
        """This test aims to verify that evaluate_flow integrates density over complete physical cells.

        Test ID: FLOW01
        Given: Nine six-unit cells with reference density two and predicted density three.
        When: Evaluate mass over both forecast frames.
        Expect: Reference mass 108, prediction 162 and absolute discrepancy 54 at every step.
        Why: A raw pixel sum would misstate physical mass and its forecast error.
        """
        trajectory = flow_trajectory(
            constant_flow(), x=[-1.0, 1.0, 3.0], y=[-3.0, 0.0, 3.0]
        )
        prediction = trajectory.targets.copy()
        prediction[..., 0] = 3.0
        result = evaluate_flow(trajectory, prediction, ["mass"], {})["mass"]
        np.testing.assert_array_equal(result["reference"], [108.0, 108.0])
        np.testing.assert_array_equal(result["prediction"], [162.0, 162.0])
        np.testing.assert_array_equal(result["error"], [54.0, 54.0])

    def test_momentum_uses_channel_descriptors_instead_of_fixed_positions(self):
        """This test aims to verify that momentum components follow named channels after storage reordering.

        Test ID: FLOW02
        Given: Density two and velocity components three and minus four stored in a shuffled channel order.
        When: Evaluate both Cartesian momentum integrals on a nine-unit domain.
        Expect: Momentum x equals 54 and momentum y equals minus 72.
        Why: Physical components must not be inferred from a hardcoded packed-channel offset.
        """
        original = flow_trajectory(constant_flow(vy=-4.0))
        order = [3, 1, 0, 2]
        trajectory = flow_trajectory(
            original.values[..., order],
            channels=[original.channels[index] for index in order],
        )
        result = evaluate_flow(trajectory, trajectory.targets, ["momentum"], {})
        np.testing.assert_array_equal(result["momentum_x"]["prediction"], [54.0, 54.0])
        np.testing.assert_array_equal(
            result["momentum_y"]["prediction"], [-72.0, -72.0]
        )
        np.testing.assert_array_equal(result["momentum_y"]["error"], [0.0, 0.0])

    def test_kinetic_energy_is_density_weighted_velocity_squared(self):
        """This test aims to verify that kinetic_energy is half the integral of density times speed squared.

        Test ID: FLOW03
        Given: Nine unit cells, density two and a constant velocity of (3,4).
        When: Evaluate kinetic energy.
        Expect: The physical integral is 225 rather than a channel-averaged mean square.
        Why: Density, pressure and velocity have different meanings and cannot be pooled into energy.
        """
        trajectory = flow_trajectory(constant_flow())
        result = evaluate_flow(trajectory, trajectory.targets, ["kinetic_energy"], {})
        np.testing.assert_array_equal(
            result["kinetic_energy"]["prediction"], [225.0, 225.0]
        )

    def test_enstrophy_uses_open_y_shear_derivatives(self):
        """This test aims to verify that enstrophy differentiates the nonperiodic shear direction without wrapping.

        Test ID: FLOW04
        Given: A three-by-three unit grid with reference v_x=2*y and prediction v_x=3*y, both v_y=0.
        When: Evaluate half the domain integral of squared vorticity.
        Expect: Reference enstrophy 18, prediction 40.5 and discrepancy 22.5.
        Why: Periodically joining the y endpoints would corrupt a laminar open-boundary shear profile.
        """
        values = constant_flow(vx=0.0, vy=0.0)
        values[..., 2] = 2 * np.arange(3.0)[None, None, :]
        trajectory = flow_trajectory(values)
        prediction = trajectory.targets.copy()
        prediction[..., 2] = 3 * np.arange(3.0)[None, None, :]
        result = evaluate_flow(trajectory, prediction, ["enstrophy"], {})["enstrophy"]
        np.testing.assert_array_equal(result["reference"], [18.0, 18.0])
        np.testing.assert_array_equal(result["prediction"], [40.5, 40.5])
        np.testing.assert_array_equal(result["error"], [22.5, 22.5])

    def test_vorticity_error_compares_fields_even_when_rms_values_match(self):
        """This test aims to verify that vorticity error is field RMSE rather than the difference of RMS magnitudes.

        Test ID: FLOW05
        Given: Opposite linear shears with equal vorticity RMS magnitude two.
        When: Evaluate vorticity diagnostics.
        Expect: Both observable RMS curves equal two but their field RMSE equals four.
        Why: Opposite rotational structure must not appear accurate merely because its magnitude matches.
        """
        values = constant_flow(vx=0.0, vy=0.0)
        values[..., 2] = 2 * np.arange(3.0)[None, None, :]
        trajectory = flow_trajectory(values)
        prediction = trajectory.targets.copy()
        prediction[..., 2] *= -1
        result = evaluate_flow(trajectory, prediction, ["vorticity"], {})["vorticity"]
        np.testing.assert_array_equal(result["prediction"], [2.0, 2.0])
        np.testing.assert_array_equal(result["reference"], [2.0, 2.0])
        np.testing.assert_array_equal(result["error"], [4.0, 4.0])
        self.assertEqual(result["error_label"], "Vorticity field RMSE")

    def test_turbulent_rms_removes_the_density_weighted_mean_shear_profile(self):
        """This test aims to verify that turbulent_rms removes each y row's Favre mean along periodic x.

        Test ID: FLOW06
        Given: A laminar shear plus x fluctuations (-1,1,-1,1) weighted by densities (1,3,1,3).
        When: Compare its turbulent RMS with a reference containing only the same laminar shear.
        Expect: Reference turbulence is zero and prediction RMS is sqrt(3/4).
        Why: A global mean would count mean shear as turbulence and an unweighted mean would give the wrong variance.
        """
        values = constant_flow(nx=4, vx=0.0, vy=0.0)
        values[..., 0] = np.array([1.0, 3.0, 1.0, 3.0])[None, :, None]
        values[..., 2] = 7 * np.arange(3.0)[None, None, :]
        trajectory = flow_trajectory(values)
        prediction = trajectory.targets.copy()
        prediction[..., 2] += np.array([-1.0, 1.0, -1.0, 1.0])[None, :, None]
        result = evaluate_flow(trajectory, prediction, ["turbulent_rms"], {})[
            "turbulent_rms"
        ]
        np.testing.assert_allclose(result["reference"], 0.0, atol=1e-15)
        np.testing.assert_allclose(result["prediction"], np.sqrt(0.75), rtol=1e-14)

    def test_positivity_reports_zero_and_negative_states_without_clipping(self):
        """This test aims to verify that positivity counts nonpositive density and pressure independently.

        Test ID: FLOW07
        Given: Nine cells with two nonpositive predicted densities and one zero predicted pressure.
        When: Evaluate positivity fractions against a strictly positive reference.
        Expect: Density fraction 2/9 and pressure fraction 1/9, with identical absolute discrepancies.
        Why: Invalid physical states should remain visible instead of being silently clipped before diagnostics.
        """
        trajectory = flow_trajectory(constant_flow())
        prediction = trajectory.targets.copy()
        prediction[:, 0, 0, 0], prediction[:, 0, 1, 0] = 0.0, -1.0
        prediction[:, 1, 1, 1] = 0.0
        result = evaluate_flow(trajectory, prediction, ["positivity"], {})
        np.testing.assert_allclose(
            result["density_nonpositive_fraction"]["prediction"], 2 / 9
        )
        np.testing.assert_allclose(
            result["pressure_nonpositive_fraction"]["error"], 1 / 9
        )

    def test_temperature_proxy_is_mass_weighted_in_native_units(self):
        """This test aims to verify that temperature reports the mass-weighted native pressure/density proxy.

        Test ID: FLOW08
        Given: Four equal-area cells with densities (1,2,3,4) and proxy temperatures (.5,1.5,2.5,5).
        When: Evaluate temperature without assuming Kelvin conversion.
        Expect: The mass-weighted proxy is 31/10 rather than the arithmetic pixel average.
        Why: Thermodynamic diagnostics must state their normalization and preserve source units.
        """
        values = constant_flow(nx=2, ny=2)
        values[..., 0] = [[1.0, 2.0], [3.0, 4.0]]
        values[..., 1] = values[..., 0] * [[0.5, 1.5], [2.5, 5.0]]
        trajectory = flow_trajectory(values)
        result = evaluate_flow(trajectory, trajectory.targets, ["temperature"], {})[
            "temperature"
        ]
        np.testing.assert_allclose(result["prediction"], 3.1)
        self.assertIn("native p/rho", result["label"])
        self.assertEqual(result["unit"], "native pressure / density")

    def test_cold_fraction_uses_an_explicit_strict_temperature_threshold(self):
        """This test aims to verify that cold_mass_fraction counts density below the declared threshold.

        Test ID: FLOW09
        Given: Densities (1,2,3,4), proxy temperatures (.5,2,4,5) and threshold two.
        When: Evaluate the cold mass fraction.
        Expect: Only the first cell contributes, giving a fraction 1/10.
        Why: Threshold equality and density weighting must not be inferred from plotting conventions.
        """
        values = constant_flow(nx=2, ny=2)
        values[..., 0] = [[1.0, 2.0], [3.0, 4.0]]
        values[..., 1] = values[..., 0] * [[0.5, 2.0], [4.0, 5.0]]
        trajectory = flow_trajectory(values)
        result = evaluate_flow(
            trajectory,
            trajectory.targets,
            ["cold_mass_fraction"],
            {"cold_temperature": 2.0},
        )
        np.testing.assert_allclose(result["cold_mass_fraction"]["prediction"], 0.1)

    def test_temperature_histogram_accounts_for_underflow_edges_and_overflow(self):
        """This test aims to verify that temperature_histogram retains all mass including outside explicit bin edges.

        Test ID: FLOW10
        Given: Densities (1,2,3,4), temperatures (.5,2,4,5) and edges (1,2,4).
        When: Compute mass-weighted temperature bins.
        Expect: Underflow/interior/interior/overflow fractions are (.1,0,.5,.4) and sum to one.
        Why: Excluding out-of-range cells or misplacing edge-equal temperatures silently loses mass.
        """
        values = constant_flow(nx=2, ny=2)
        values[..., 0] = [[1.0, 2.0], [3.0, 4.0]]
        values[..., 1] = values[..., 0] * [[0.5, 2.0], [4.0, 5.0]]
        trajectory = flow_trajectory(values)
        result = evaluate_flow(
            trajectory,
            trajectory.targets,
            ["temperature_histogram"],
            {"temperature_bins": [1.0, 2.0, 4.0]},
        )
        names = [
            "temperature_histogram_underflow",
            "temperature_histogram_000",
            "temperature_histogram_001",
            "temperature_histogram_overflow",
        ]
        fractions = np.array([result[name]["prediction"] for name in names])
        np.testing.assert_allclose(
            fractions, np.repeat(np.array([0.1, 0.0, 0.5, 0.4])[:, None], 2, axis=1)
        )
        np.testing.assert_allclose(fractions.sum(axis=0), 1.0)

    def test_internal_energy_uses_explicit_gamma(self):
        """This test aims to verify that internal_energy follows the declared ideal-gas gamma.

        Test ID: FLOW11
        Given: Nine unit cells with pressure six and gamma 5/3.
        When: Evaluate pressure/(gamma-1) integrated over the domain.
        Expect: Internal energy 81 at each forecast step.
        Why: Guessing gamma changes the physical energy scale even when pressure predictions are identical.
        """
        trajectory = flow_trajectory(constant_flow())
        result = evaluate_flow(
            trajectory, trajectory.targets, ["internal_energy"], {"gamma": 5 / 3}
        )
        np.testing.assert_allclose(result["internal_energy"]["prediction"], 81.0)

    def test_total_energy_adds_internal_and_kinetic_integrals(self):
        """This test aims to verify that total_energy sums physically distinct internal and kinetic energies.

        Test ID: FLOW12
        Given: Density two, pressure six, velocity (3,4), area nine and gamma 5/3.
        When: Evaluate total energy.
        Expect: 81 internal plus 225 kinetic gives 306.
        Why: A mean square of all primitive channels is not a total-energy observable.
        """
        trajectory = flow_trajectory(constant_flow())
        result = evaluate_flow(
            trajectory, trajectory.targets, ["total_energy"], {"gamma": 5 / 3}
        )
        np.testing.assert_allclose(result["total_energy"]["prediction"], 306.0)

    def test_mass_balance_uses_observed_anchor_actual_times_and_oriented_boundary_flux(
        self,
    ):
        """This test aims to verify that mass_balance integrates outward boundary flux from the observed history anchor.

        Test ID: FLOW13
        Given: Descending y, area 36, reference density two, predicted density three, v_y=y and target times two/four after anchor one.
        When: Evaluate the stored-frame trapezoid boundary-flux balance.
        Expect: Reference residuals (48,144), prediction residuals (96,240) and errors (48,96).
        Why: Replacing physical times, reversing boundary signs or anchoring to predicted mass would change the budget.
        """
        values = constant_flow(frames=4, vx=0.0, vy=0.0)
        values[..., 3] = np.array([4.0, 2.0, 0.0])[None, None, :]
        trajectory = flow_trajectory(
            values,
            x=[1.0, 3.0, 5.0],
            y=[4.0, 2.0, 0.0],
            times=[0.0, 1.0, 2.0, 4.0],
            history=2,
        )
        prediction = trajectory.targets.copy()
        prediction[..., 0] = 3.0
        result = evaluate_flow(trajectory, prediction, ["mass_balance"], {})[
            "mass_balance"
        ]
        np.testing.assert_allclose(result["reference"], [48.0, 144.0])
        np.testing.assert_allclose(result["prediction"], [96.0, 240.0])
        np.testing.assert_allclose(result["error"], [48.0, 96.0])

    def test_basic_kinetic_energy_does_not_clip_negative_density(self):
        """This test aims to verify that basic kinetic-energy reporting preserves signed invalid density states.

        Test ID: FLOW14
        Given: A positive reference and a prediction with uniform density minus two and velocity (3,4).
        When: Request kinetic energy without requesting thermodynamic diagnostics.
        Expect: Predicted energy is minus 225 and the physical discrepancy is 450.
        Why: Clipping would hide invalid forecast states and alter the observable being measured.
        """
        trajectory = flow_trajectory(constant_flow())
        prediction = trajectory.targets.copy()
        prediction[..., 0] = -2.0
        result = evaluate_flow(trajectory, prediction, ["kinetic_energy"], {})[
            "kinetic_energy"
        ]
        np.testing.assert_array_equal(result["prediction"], [-225.0, -225.0])
        np.testing.assert_array_equal(result["error"], [450.0, 450.0])

    def test_thermodynamic_metrics_reject_nonpositive_density(self):
        """This test aims to verify that thermodynamic metrics refuse undefined pressure/density proxies.

        Test ID: FLOW15
        Given: One predicted density equal to zero or below zero.
        When: Request a mass-weighted temperature proxy.
        Expect: A density ValueError explains that nonpositive states are not clipped.
        Why: Dividing by or silently repairing invalid density would make thermodynamic results misleading.
        """
        trajectory = flow_trajectory(constant_flow())
        for value in (0.0, -1.0):
            prediction = trajectory.targets.copy()
            prediction[:, 0, 0, 0] = value
            with (
                self.subTest(density=value),
                self.assertRaisesRegex(ValueError, "density.*nonpositive states"),
            ):
                evaluate_flow(trajectory, prediction, ["temperature"], {})

    def test_thermodynamic_metrics_reject_nonpositive_pressure(self):
        """This test aims to verify that thermodynamic diagnostics reject nonpositive pressure explicitly.

        Test ID: FLOW16
        Given: A positive density and one predicted pressure equal to zero.
        When: Request internal energy with valid gamma.
        Expect: A pressure ValueError before an invalid physical thermodynamic result is reported.
        Why: Positive internal-energy assumptions must not silently be applied to an invalid forecast.
        """
        trajectory = flow_trajectory(constant_flow())
        prediction = trajectory.targets.copy()
        prediction[:, 0, 0, 1] = 0.0
        with self.assertRaisesRegex(ValueError, "pressure.*nonpositive states"):
            evaluate_flow(trajectory, prediction, ["internal_energy"], {"gamma": 5 / 3})

    def test_energy_rejects_missing_or_invalid_gamma(self):
        """This test aims to verify that internal-energy conversion requires a finite explicit gamma above one.

        Test ID: FLOW17
        Given: Valid positive states and missing, boolean, nonfinite or nonphysical gamma declarations.
        When: Request internal energy.
        Expect: A gamma ValueError for each declaration.
        Why: Thermodynamic constants must remain explicit scientific inputs rather than guessed defaults.
        """
        trajectory = flow_trajectory(constant_flow())
        for options in ({}, {"gamma": True}, {"gamma": 1.0}, {"gamma": np.inf}):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "gamma"),
            ):
                evaluate_flow(
                    trajectory, trajectory.targets, ["internal_energy"], options
                )

    def test_cold_fraction_rejects_missing_or_nonpositive_threshold(self):
        """This test aims to verify that cold_mass_fraction requires an explicit positive finite threshold.

        Test ID: FLOW18
        Given: Valid positive states and no threshold, zero, a negative number or NaN.
        When: Request cold mass fraction.
        Expect: A cold_temperature ValueError.
        Why: The definition of cold gas must not depend on an implicit dataset-specific guess.
        """
        trajectory = flow_trajectory(constant_flow())
        for options in (
            {},
            {"cold_temperature": 0.0},
            {"cold_temperature": -1.0},
            {"cold_temperature": np.nan},
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "cold_temperature"),
            ):
                evaluate_flow(
                    trajectory, trajectory.targets, ["cold_mass_fraction"], options
                )

    def test_histogram_rejects_nonincreasing_or_missing_edges(self):
        """This test aims to verify that temperature_histogram uses only explicit positive increasing bin edges.

        Test ID: FLOW19
        Given: Missing, repeated, reversed, zero-valued or nonfinite edges.
        When: Request mass-weighted temperature histograms.
        Expect: A temperature_bins ValueError.
        Why: Ambiguous histogram bins would make cross-model distributions incomparable.
        """
        trajectory = flow_trajectory(constant_flow())
        for options in (
            {},
            {"temperature_bins": [1.0, 1.0]},
            {"temperature_bins": [2.0, 1.0]},
            {"temperature_bins": [0.0, 1.0]},
            {"temperature_bins": [1.0, np.inf]},
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "temperature_bins"),
            ):
                evaluate_flow(
                    trajectory, trajectory.targets, ["temperature_histogram"], options
                )

    def test_every_descriptor_has_finite_float64_step_curves_and_explicit_error_units(
        self,
    ):
        """This test aims to verify that every flow diagnostic follows the common numerical report contract.

        Test ID: FLOW20
        Given: Valid positive states and explicit gamma, cold threshold and histogram bins.
        When: Evaluate every supported flow diagnostic together.
        Expect: Every observable and error is a finite float64 forecast-step vector with labels and units.
        Why: Reports must aggregate signed observables and nonnegative discrepancies without retaining spatial fields.
        """
        trajectory = flow_trajectory(constant_flow())
        metrics = [
            "mass",
            "mass_balance",
            "momentum",
            "kinetic_energy",
            "enstrophy",
            "vorticity",
            "turbulent_rms",
            "positivity",
            "temperature",
            "cold_mass_fraction",
            "temperature_histogram",
            "internal_energy",
            "total_energy",
        ]
        result = evaluate_flow(
            trajectory,
            trajectory.targets,
            metrics,
            {
                "gamma": 5 / 3,
                "cold_temperature": 1.0,
                "temperature_bins": [1.0, 2.0, 4.0],
            },
        )
        for name, descriptor in result.items():
            with self.subTest(metric=name):
                for key in ("label", "unit", "error_label", "error_unit"):
                    self.assertIsInstance(descriptor[key], str)
                    self.assertTrue(descriptor[key])
                for key in ("prediction", "reference", "error"):
                    self.assertEqual(descriptor[key].dtype, np.float64)
                    self.assertEqual(descriptor[key].shape, (2,))
                    self.assertTrue(np.isfinite(descriptor[key]).all())
                self.assertTrue(np.all(descriptor["error"] >= 0))

    def test_unrequested_channels_are_not_required(self):
        """This test aims to verify that mass-only scoring requires only a named density channel.

        Test ID: FLOW21
        Given: A single-channel density trajectory with no pressure or velocity.
        When: Request only mass.
        Expect: Density is integrated successfully without requiring unrelated fields.
        Why: Generated problems and reduced field selections should retain reusable independent diagnostics.
        """
        trajectory = flow_trajectory(
            constant_flow()[..., :1], channels=[Channel("density", None, None)]
        )
        result = evaluate_flow(trajectory, trajectory.targets, ["mass"], {})
        np.testing.assert_array_equal(result["mass"]["reference"], [18.0, 18.0])

    def test_flow_scoring_preserves_caller_arrays(self):
        """This test aims to verify that flow diagnostics do not mutate source observations or predictions.

        Test ID: FLOW22
        Given: Read-only prediction and reference arrays with recorded bytes.
        When: Evaluate vorticity, kinetic energy and mass balance.
        Expect: Every input field remains byte-identical.
        Why: The same physical states are reused by independent metrics and model comparisons.
        """
        trajectory = flow_trajectory(constant_flow())
        prediction = trajectory.targets.copy()
        before = trajectory.values.tobytes(), prediction.tobytes()
        trajectory.values.flags.writeable = False
        prediction.flags.writeable = False
        evaluate_flow(
            trajectory, prediction, ["vorticity", "kinetic_energy", "mass_balance"], {}
        )
        self.assertEqual((trajectory.values.tobytes(), prediction.tobytes()), before)

    def test_unknown_metric_selection_is_rejected(self):
        """This test aims to verify that evaluate_flow refuses undeclared diagnostic names.

        Test ID: FLOW23
        Given: A valid trajectory and the misspelled metric kenetic_energy.
        When: Evaluate the selected diagnostics.
        Expect: An unknown-metric ValueError names the unsupported request.
        Why: A typo must not silently omit a scientific result from a comparison.
        """
        trajectory = flow_trajectory(constant_flow())
        with self.assertRaisesRegex(ValueError, "unknown.*kenetic_energy"):
            evaluate_flow(trajectory, trajectory.targets, ["kenetic_energy"], {})

    def test_empty_selection_does_not_require_flow_metadata(self):
        """This test aims to verify that an empty flow selection performs no unrelated data validation.

        Test ID: FLOW24
        Given: No requested flow diagnostics and an object without flow channels or coordinates.
        When: Evaluate the empty selection.
        Expect: An empty result without reading fields.
        Why: Optional physical evaluation must leave unrelated generated experiments usable.
        """
        self.assertEqual(evaluate_flow(object(), None, [], {}), {})

    def test_prediction_shape_must_match_the_complete_target(self):
        """This test aims to verify that flow scoring refuses a truncated forecast trajectory.

        Test ID: FLOW25
        Given: Two target frames and only the first predicted frame.
        When: Evaluate mass.
        Expect: A target-shape ValueError.
        Why: Comparing different horizons would silently omit part of the declared test forecast.
        """
        trajectory = flow_trajectory(constant_flow())
        with self.assertRaisesRegex(ValueError, "match trajectory.targets"):
            evaluate_flow(trajectory, trajectory.targets[:1], ["mass"], {})

    def test_required_missing_velocity_component_is_not_inferred(self):
        """This test aims to verify that momentum scoring requires explicit Cartesian velocity descriptors.

        Test ID: FLOW26
        Given: A density-only trajectory and a request for vector momentum.
        When: Evaluate physical diagnostics.
        Expect: A missing velocity-x channel ValueError.
        Why: Density, array shape and source aliases do not identify an unstored physical vector.
        """
        trajectory = flow_trajectory(
            constant_flow()[..., :1], channels=[Channel("density", None, None)]
        )
        with self.assertRaisesRegex(ValueError, "velocity.*x"):
            evaluate_flow(trajectory, trajectory.targets, ["momentum"], {})

    def test_nonfinite_prediction_is_rejected_without_replacement(self):
        """This test aims to verify that flow scoring refuses nonfinite forecast values.

        Test ID: FLOW27
        Given: One predicted density equal to NaN.
        When: Evaluate physical mass.
        Expect: A finite-prediction ValueError.
        Why: Evaluation cannot hide failed model predictions by replacing them with a valid physical state.
        """
        trajectory = flow_trajectory(constant_flow())
        prediction = trajectory.targets.copy()
        prediction[:, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "prediction.*finite"):
            evaluate_flow(trajectory, prediction, ["mass"], {})

    def test_favre_turbulent_rms_rejects_nonpositive_density_weights(self):
        """This test aims to verify that Favre turbulent RMS requires positive physical mass weights.

        Test ID: FLOW28
        Given: A predicted zero-density cell and otherwise finite velocity fields.
        When: Evaluate turbulent RMS.
        Expect: A Favre-density ValueError rather than clipping or signed variance weights.
        Why: A mass-weighted RMS requires valid physical weights even without a pressure diagnostic.
        """
        trajectory = flow_trajectory(constant_flow())
        prediction = trajectory.targets.copy()
        prediction[:, 0, 0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "Favre.*density"):
            evaluate_flow(trajectory, prediction, ["turbulent_rms"], {})

    def test_mass_balance_rejects_nonincreasing_observation_times(self):
        """This test aims to verify that mass_balance requires an increasing physical integration coordinate.

        Test ID: FLOW29
        Given: Valid fields with a repeated target observation time.
        When: Evaluate the approximate stored-frame mass budget.
        Expect: An observation-time ValueError.
        Why: Flux accumulation cannot invent elapsed time from frame indices or repeated timestamps.
        """
        trajectory = flow_trajectory(constant_flow(), times=[0.0, 1.0, 1.0])
        with self.assertRaisesRegex(
            ValueError, "increasing physical observation times"
        ):
            evaluate_flow(trajectory, trajectory.targets, ["mass_balance"], {})
