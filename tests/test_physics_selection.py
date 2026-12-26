"""Check explicit selection of evaluation-only physical diagnostics."""

import unittest

from operatorbench.inference.physical_metrics import (
    default_physics_profiles,
    normalize_physics_selection,
    physics_profiles,
)

FLOW = "turbulent_radiative_layer_2D"
ACOUSTIC = "helmholtz_staircase"


class PhysicsSelectionTests(unittest.TestCase):
    def test_defaults_select_source_specific_diagnostics(self):
        """This test aims to verify that default profiles select source-specific physical quantities.

        Test ID: PSEL01
        Given: Both supported native Well problems.
        When: Obtain default physical evaluation profiles.
        Expect: Flow includes mass/enstrophy/positivity and acoustics has exactly amplitude/phase/harmonic/power.
        Why: Fluid conservation metrics must not be assigned to a complex acoustic pressure field.
        """
        profiles = default_physics_profiles()
        self.assertTrue(
            {"mass", "enstrophy", "positivity"}.issubset(profiles[FLOW]["metrics"])
        )
        self.assertEqual(
            profiles[ACOUSTIC]["metrics"],
            ["amplitude", "phase", "harmonic", "pressure_power"],
        )

    def test_none_disables_physical_scoring(self):
        """This test aims to verify that None explicitly disables physical scoring.

        Test ID: PSEL02
        Given: A supported radiative source with no diagnostic selection.
        When: Normalize its profile.
        Expect: An empty metric list and empty options.
        Why: Existing direct driver calls must retain ordinary error-only evaluation.
        """
        self.assertEqual(
            normalize_physics_selection(FLOW),
            {"dataset": FLOW, "metrics": [], "options": {}},
        )

    def test_omitted_dataset_is_disabled(self):
        """This test aims to verify that an omitted source receives no unsolicited diagnostics.

        Test ID: PSEL03
        Given: An explicit file selecting only flow mass.
        When: Normalize both dataset profiles.
        Expect: The acoustic metric list is empty.
        Why: A selective configuration must not silently enable defaults for an omitted experiment.
        """
        profiles = physics_profiles({FLOW: {"metrics": ["mass"]}})
        self.assertEqual(profiles[FLOW]["metrics"], ["mass"])
        self.assertEqual(profiles[ACOUSTIC]["metrics"], [])

    def test_duplicate_metric_names_are_rejected(self):
        """This test aims to verify that physical metric selections reject duplicate names.

        Test ID: PSEL04
        Given: Two entries naming mass.
        When: Normalize the flow profile.
        Expect: A ValueError naming duplicates.
        Why: Duplicate names cannot define two independently owned report columns.
        """
        with self.assertRaisesRegex(ValueError, "duplicate"):
            normalize_physics_selection(FLOW, {"metrics": ["mass", "mass"]})

    def test_metric_must_belong_to_the_selected_problem(self):
        """This test aims to verify that selections reject a quantity unavailable for the problem.

        Test ID: PSEL05
        Given: Acoustic phase requested for density/velocity flow.
        When: Normalize the profile.
        Expect: A ValueError identifying unsupported phase.
        Why: A plausible metric name must not trigger an unrelated physical interpretation.
        """
        with self.assertRaisesRegex(ValueError, "unsupported.*phase"):
            normalize_physics_selection(FLOW, {"metrics": ["phase"]})

    def test_unknown_options_are_rejected(self):
        """This test aims to verify that option spelling errors are rejected.

        Test ID: PSEL06
        Given: A mass profile containing the misspelled option gama.
        When: Normalize the profile.
        Expect: A ValueError naming gama.
        Why: Ignoring misspelled physical parameters would produce an unintended experiment.
        """
        with self.assertRaisesRegex(ValueError, "unknown.*gama"):
            normalize_physics_selection(
                FLOW, {"metrics": ["mass"], "options": {"gama": 1.4}}
            )

    def test_internal_energy_requires_explicit_gamma(self):
        """This test aims to verify that thermal energy requires an explicit equation of state.

        Test ID: PSEL07
        Given: Internal or total energy without gamma.
        When: Normalize each requested profile.
        Expect: A ValueError naming gamma.
        Why: Pressure cannot be converted to internal energy through an invented material parameter.
        """
        for metric in ("internal_energy", "total_energy"):
            with (
                self.subTest(metric=metric),
                self.assertRaisesRegex(ValueError, "gamma"),
            ):
                normalize_physics_selection(FLOW, {"metrics": [metric]})

    def test_gamma_must_be_finite_and_greater_than_one(self):
        """This test aims to verify that gamma respects the ideal-gas thermal-energy domain.

        Test ID: PSEL08
        Given: Gamma values below or at one, infinite, or NaN.
        When: Normalize a thermal-energy selection.
        Expect: A ValueError before numerical scoring.
        Why: The factor one over gamma minus one must have a finite positive meaning.
        """
        for gamma in (0, 1, float("inf"), float("nan")):
            with self.subTest(gamma=gamma), self.assertRaises(ValueError):
                normalize_physics_selection(
                    FLOW, {"metrics": ["internal_energy"], "options": {"gamma": gamma}}
                )

    def test_cold_fraction_requires_an_explicit_threshold(self):
        """This test aims to verify that phase fractions require a declared temperature threshold.

        Test ID: PSEL09
        Given: Cold mass fraction without cold_temperature.
        When: Normalize the selection.
        Expect: A ValueError naming cold_temperature.
        Why: Test data must not be used to fit a favorable phase definition.
        """
        with self.assertRaisesRegex(ValueError, "cold_temperature"):
            normalize_physics_selection(FLOW, {"metrics": ["cold_mass_fraction"]})

    def test_temperature_histogram_requires_explicit_edges(self):
        """This test aims to verify that histograms require declared bin edges.

        Test ID: PSEL10
        Given: Temperature histogram without temperature_bins.
        When: Normalize the selection.
        Expect: A ValueError naming temperature_bins.
        Why: Every model and seed must use the same predeclared temperature intervals.
        """
        with self.assertRaisesRegex(ValueError, "temperature_bins"):
            normalize_physics_selection(FLOW, {"metrics": ["temperature_histogram"]})

    def test_profile_copies_caller_owned_lists(self):
        """This test aims to verify that normalized profiles own their nested selection lists.

        Test ID: PSEL11
        Given: Caller-owned metric and temperature-edge lists.
        When: Normalize then mutate both caller lists.
        Expect: The normalized profile preserves its original metric and edges.
        Why: Later caller mutation must not change the recorded scientific definition.
        """
        supplied = {
            "metrics": ["temperature_histogram"],
            "options": {"temperature_bins": [1, 2]},
        }
        result = normalize_physics_selection(FLOW, supplied)
        supplied["metrics"].clear()
        supplied["options"]["temperature_bins"][0] = 9
        self.assertEqual(result["metrics"], ["temperature_histogram"])
        self.assertEqual(result["options"]["temperature_bins"], [1, 2])

    def test_saved_profile_cannot_name_another_dataset(self):
        """This test aims to verify that saved profile identities match their requested source.

        Test ID: PSEL12
        Given: A flow request carrying the acoustic dataset identity.
        When: Normalize its saved profile.
        Expect: A ValueError naming the differing dataset.
        Why: Report profiles must not be replayed against a different physical problem.
        """
        with self.assertRaisesRegex(ValueError, "dataset differs"):
            normalize_physics_selection(FLOW, {"dataset": ACOUSTIC, "metrics": []})

    def test_unknown_dataset_keys_are_rejected(self):
        """This test aims to verify that per-dataset files reject unknown source names.

        Test ID: PSEL13
        Given: A misspelled dataset key.
        When: Normalize the complete profile file.
        Expect: A ValueError naming the unknown dataset.
        Why: A typo must not disable the intended diagnostics without notice.
        """
        with self.assertRaisesRegex(ValueError, "unknown.*datasets"):
            physics_profiles({"turbulent_radiative_layer_2d": {"metrics": []}})

    def test_histogram_edges_must_increase(self):
        """This test aims to verify that temperature bins form strictly increasing intervals.

        Test ID: PSEL14
        Given: Repeated or reversed positive temperature edges.
        When: Normalize each histogram profile.
        Expect: A ValueError identifying increasing edges.
        Why: Overlapping or zero-width bins cannot define consistent phase fractions.
        """
        for edges in ([1, 1], [2, 1]):
            with (
                self.subTest(edges=edges),
                self.assertRaisesRegex(ValueError, "increasing"),
            ):
                normalize_physics_selection(
                    FLOW,
                    {
                        "metrics": ["temperature_histogram"],
                        "options": {"temperature_bins": edges},
                    },
                )

    def test_boolean_mask_option_is_not_an_integer_declaration(self):
        """This test aims to verify that mask convention uses an explicit integer declaration.

        Test ID: PSEL15
        Given: Boolean True as fluid_mask_value.
        When: Normalize the acoustic profile.
        Expect: A ValueError naming fluid_mask_value.
        Why: Physical mask interpretation must be a declared zero or one, not an implicitly coerced flag.
        """
        with self.assertRaisesRegex(ValueError, "fluid_mask_value"):
            normalize_physics_selection(
                ACOUSTIC,
                {"metrics": ["amplitude"], "options": {"fluid_mask_value": True}},
            )
