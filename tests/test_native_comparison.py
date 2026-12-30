"""Check native rectangular and static-channel contracts in comparison settings."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from operatorbench.data.case_data import load_source_case
from operatorbench.experiments import comparisons, run_models
from operatorbench.experiments.experiment_config import (
    _comparison_experiment,
    load_comparison,
    load_experiment,
)
from test_well_baseline import baseline_spec, write_campaign


def native_models():
    """Return small independent operators without changing their data contract."""
    return {
        "fno": {"hidden_channels": 2, "n_modes": [2, 2], "n_layers": 1},
        "sno": {"hidden_channels": 2, "n_layers": 1, "shears": []},
        "lsno": {
            "shears": [],
            "core_width": 2,
            "core_layers": 1,
            "warp_flows": 1,
            "warp_width": 2,
            "warp_modes": 1,
            "warp_layers": 1,
            "warp_sigma": 0.5,
            "warp_steps": 1,
        },
    }


class NativeComparisonSettingsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="native-comparison-settings-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.case = load_source_case(baseline_spec(self.root), 0)
        self.path = write_campaign(self.root, self.case)
        self.configuration = json.loads(self.path.read_text())
        self.configuration["models"] = native_models()

    def single_settings(self, name, **parameters):
        """Resolve one model against the same declared native pressure-and-mask task."""
        configuration = deepcopy(self.configuration)
        configuration.pop("models")
        configuration.pop("visualization")
        values = {
            "history": 2,
            "channels_per_frame": 2,
            "static_channels": 1,
            "grid_size": [2, 3],
            **native_models()[name],
            **parameters,
        }
        configuration["model"] = {"model": name, "parameters": values}
        self.path.write_text(json.dumps(configuration), encoding="utf-8")
        return load_experiment(self.path)

    def test_in_memory_campaign_resolution_matches_file_loading(self):
        """This test aims to verify that campaign validation needs no saved JSON file.

        Test ID: NC01
        Given: One native campaign declaring FNO, SNO and LSNO in that order.
        When: Resolve its in-memory declaration and then load its equivalent JSON.
        Expect: Both canonical plans match and validation leaves its input unchanged.
        Why: Configuration writers need complete validation before publishing files.
        """
        original = deepcopy(self.configuration)
        declaration = self.root / "not-written.json"
        actual = _comparison_experiment(self.configuration, declaration, 0)
        self.assertFalse(declaration.exists())
        self.path.write_text(json.dumps(self.configuration), encoding="utf-8")
        self.assertEqual(actual, load_comparison(self.path, case_index=0))
        self.assertEqual(self.configuration, original)
        self.assertEqual(actual["comparison"]["models"], ["fno", "sno", "lsno"])

    def test_shearlet_config_resolves_rectangular_training_grid(self):
        """This test aims to verify that shearlet configuration preserves both grid axes.

        Test ID: NC02
        Given: A native 2-by-3 grid with one selected mask and no training-grid override.
        When: Resolve separate SNO and LSNO declarations.
        Expect: Both the inference and training grids remain [2,3], with one static channel.
        Why: Deriving a square from the first axis would change the native field shape.
        """
        for name in ("sno", "lsno"):
            with self.subTest(model=name):
                parameters = self.single_settings(name)["model"]["parameters"]
                self.assertEqual(parameters["grid_size"], [2, 3])
                self.assertEqual(parameters["train_grid_size"], [2, 3])
                self.assertEqual(parameters["static_channels"], 1)

    def test_shearlet_config_rejects_malformed_grid_shapes(self):
        """This test aims to verify that grid declarations contain two valid dimensions.

        Test ID: NC03
        Given: Scalar or axis-pair grids with missing, extra, boolean or sub-two dimensions.
        When: Resolve SNO and LSNO settings for each malformed grid.
        Expect: A TypeError or ValueError names model.parameters.grid_size.
        Why: Invalid rectangular settings must fail before allocating model parameters.
        """
        for name in ("sno", "lsno"):
            for size in (1, True, "2", [2], [2, 3, 4], [2, True], [2, 0]):
                with self.subTest(model=name, grid_size=size):
                    with self.assertRaisesRegex(
                        (TypeError, ValueError), "model.parameters.grid_size"
                    ):
                        self.single_settings(name, grid_size=size)

    def test_shearlet_config_rejects_malformed_training_grid(self):
        """This test aims to verify that the reference grid obeys the same axis contract.

        Test ID: NC04
        Given: A valid rectangular inference grid with train_grid_size=[2,0].
        When: Resolve SNO and LSNO settings.
        Expect: A ValueError names model.parameters.train_grid_size.
        Why: Shear schedules and transport scaling must not derive from invalid reference axes.
        """
        for name in ("sno", "lsno"):
            with self.subTest(model=name):
                with self.assertRaisesRegex(
                    ValueError, "model.parameters.train_grid_size"
                ):
                    self.single_settings(name, train_grid_size=[2, 0])

    def test_shearlet_config_requires_declared_static_input_capacity(self):
        """This test aims to verify that selected static fields have declared input channels.

        Test ID: NC05
        Given: One selected native mask and static_channels=0.
        When: Resolve SNO and LSNO settings without reading the native channel layout.
        Expect: A ValueError identifies the omitted selected static fields.
        Why: A geometry mask must not be silently discarded from a conditioned experiment.
        """
        for name in ("sno", "lsno"):
            with self.subTest(model=name):
                with self.assertRaisesRegex(
                    ValueError, "static_channels.*selected static fields"
                ):
                    self.single_settings(name, static_channels=0)

    def test_shearlet_config_rejects_static_channels_without_static_selection(self):
        """This test aims to verify that static input channels require selected source fields.

        Test ID: NC06
        Given: No static field selection and static_channels=1.
        When: Resolve SNO and LSNO settings.
        Expect: A ValueError explains that static_channels requires selected static fields.
        Why: Extra channels must describe actual source data rather than a hidden model input.
        """
        self.configuration["data"]["cases"][0]["task"]["static_fields"] = []
        for name in ("sno", "lsno"):
            with self.subTest(model=name):
                with self.assertRaisesRegex(
                    ValueError, "static_channels requires selected static fields"
                ):
                    self.single_settings(name)

    def test_loaded_layout_requires_exact_shearlet_static_channel_count(self):
        """This test aims to verify that runtime static inputs match inspected channel metadata.

        Test ID: NC07
        Given: One selected scalar mask but a declaration reserving two static channels.
        When: Build SNO and LSNO against the loaded native layout.
        Expect: A ValueError identifies the mismatch with the actual static channels.
        Why: A selected field may have several components, so exact equality needs native metadata.
        """
        for name in ("sno", "lsno"):
            with self.subTest(model=name):
                settings = self.single_settings(name, static_channels=2)
                with self.assertRaisesRegex(
                    ValueError, "static_channels must match the data static channels"
                ):
                    run_models._model(settings, self.case)

    def test_loaded_layout_requires_both_shearlet_spatial_axes(self):
        """This test aims to verify that runtime grids match the entire native spatial shape.

        Test ID: NC08
        Given: Native 2-by-3 fields and a model declaring a 2-by-4 grid.
        When: Build SNO and LSNO against the loaded native layout.
        Expect: A ValueError identifies the grid mismatch.
        Why: Matching only the height would allow a rectangular width to be silently lost.
        """
        for name in ("sno", "lsno"):
            with self.subTest(model=name):
                settings = self.single_settings(name, grid_size=[2, 4])
                with self.assertRaisesRegex(
                    ValueError, "grid_size must match the data grid"
                ):
                    run_models._model(settings, self.case)

    def test_campaign_derives_native_dimensions_and_static_channels_for_every_model(
        self,
    ):
        """This test aims to verify that campaigns construct all models on one native layout.

        Test ID: NC09
        Given: Two pressure channels, history two, a 2-by-3 grid and one scalar mask.
        When: Derive and build FNO, SNO and LSNO settings for the same official case.
        Expect: FNO has five inputs/two outputs; shearlet models have [2,3] and one static input.
        Why: Model comparisons must keep every native dynamic and conditioning component aligned.
        """
        plan = _comparison_experiment(self.configuration, self.path, 0)
        for name in ("fno", "sno", "lsno"):
            with self.subTest(model=name):
                settings = comparisons._comparison_model_settings(
                    plan["experiment"],
                    plan["comparison"],
                    self.case,
                    name,
                )
                parameters = settings["model"]["parameters"]
                self.assertEqual(settings["run"]["test_checkpoint"], "best")
                self.assertFalse(settings["pretraining"]["enabled"])
                if name == "fno":
                    self.assertEqual(parameters["in_channels"], 5)
                    self.assertEqual(parameters["out_channels"], 2)
                else:
                    self.assertEqual(parameters["grid_size"], [2, 3])
                    self.assertEqual(parameters["train_grid_size"], [2, 3])
                    self.assertEqual(parameters["channels_per_frame"], 2)
                    self.assertEqual(parameters["static_channels"], 1)


if __name__ == "__main__":
    unittest.main()
