"""Check the model and fold comparison configuration."""

import json
from pathlib import Path
import tempfile
import unittest

from operatorbench.experiment_config import load_comparison, load_experiment

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "all_experiments.json"


class ComparisonConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "experiment.json"
        self.config = json.loads(EXAMPLE.read_text())
        case = next(case for case in self.config["data"]["cases"] if case["name"] == "diffusion_isotropic")
        case["name"] = "diffusion"
        case["path"] = "../runs/diffusion-data"
        self.config["data"]["cases"] = [case]
        del self.config["data"]["root"]
        self.config["data"]["split"]["n_splits"] = 10
        self.config["data"]["folds"] = [0]
        self.config["models"] = {"lsno": {}, "sno": {}, "fno": {}}
        self.config["run"]["case"] = "diffusion"

    def load(self):
        self.path.write_text(json.dumps(self.config))
        return load_comparison(self.path)

    def test_no_case_needs_to_be_selected(self):
        """This test aims to verify that a comparison configuration can omit a selected case.

        Test ID: CC28
        Given: Valid cases and run settings with no case field.
        When: Load the comparison settings.
        Expect: The resolved run has no selected case.
        Why: The runner can compare every configured problem without a default problem.
        """
        del self.config["run"]["case"]
        self.assertIsNone(self.load()["experiment"]["run"]["case"])

    def test_configured_model_order(self):
        """This test aims to verify that comparison keeps the configured model order.

        Test ID: CC01
        Given: A models object listing LSNO, SNO and FNO in that order.
        When: Load the comparison configuration.
        Expect: The model names are lsno, sno and fno in that order.
        Why: Models must run in the order chosen in the configuration.
        """
        self.assertEqual(self.load()["comparison"]["models"], ["lsno", "sno", "fno"])

    def test_selected_fold_is_kept(self):
        """This test aims to verify that the comparison uses the selected fold.

        Test ID: CC02
        Given: An experiment selecting fold three in data.folds.
        When: Load the comparison configuration.
        Expect: The selected comparison folds contain only fold three.
        Why: The comparison must use the experiment's explicit split.
        """
        self.config["data"]["folds"] = [3]
        self.assertEqual(self.load()["comparison"]["folds"], [3])

    def test_configured_trajectory_count_is_five(self):
        """This test aims to verify that the image count is five trajectories per role.

        Test ID: CC03
        Given: An experiment specifying five trajectories per role.
        When: Load the comparison configuration.
        Expect: trajectories_per_role is five.
        Why: The requested train and validation inspection count must be explicit.
        """
        self.assertEqual(self.load()["comparison"]["trajectories_per_role"], 5)

    def test_user_can_select_models_in_order(self):
        """This test aims to verify that a comparison retains the requested model order.

        Test ID: CC04
        Given: A model selection containing fno followed by lsno.
        When: Load the comparison configuration.
        Expect: The same two names appear in that order.
        Why: Users must control which models run and in what order.
        """
        self.config["models"] = {"fno": {}, "lsno": {}}
        self.assertEqual(self.load()["comparison"]["models"], ["fno", "lsno"])

    def test_user_can_select_folds(self):
        """This test aims to verify that a comparison retains the requested folds.

        Test ID: CC05
        Given: A ten-fold split and comparison folds seven and two.
        When: Load the comparison configuration.
        Expect: The selected folds are seven and two in that order.
        Why: The comparison must use the saved memberships selected by the user.
        """
        self.config["data"]["folds"] = [7, 2]
        self.assertEqual(self.load()["comparison"]["folds"], [7, 2])

    def test_user_can_choose_trajectory_count(self):
        """This test aims to verify that the image trajectory count is configurable.

        Test ID: CC06
        Given: A comparison requesting two trajectories per role.
        When: Load the comparison configuration.
        Expect: trajectories_per_role is two.
        Why: Users should be able to control the number of inspection images.
        """
        self.config["visualization"]["trajectories_per_role"] = 2
        self.assertEqual(self.load()["comparison"]["trajectories_per_role"], 2)

    def test_model_parameters_are_kept_separately(self):
        """This test aims to verify that each selected model keeps its constructor overrides.

        Test ID: CC07
        Given: An FNO width of eight and an LSNO core width of six.
        When: Load the comparison configuration.
        Expect: Each override remains attached to its named model.
        Why: Architectures have different constructor settings.
        """
        self.config["models"] = {
            "fno": {"hidden_channels": 8},
            "lsno": {"core_width": 6},
            "sno": {},
        }
        parameters = self.load()["comparison"]["model_parameters"]
        self.assertEqual(parameters["fno"], {"hidden_channels": 8})
        self.assertEqual(parameters["lsno"]["core_width"], 6)
        self.assertEqual(parameters["sno"], {})

    def test_explicit_architecture_settings_are_used(self):
        """This test aims to verify that comparison retains explicit architecture settings.

        Test ID: CC16
        Given: An LSNO model with core width six.
        When: Load the campaign configuration.
        Expect: The LSNO comparison parameters contain core width six.
        Why: An explicit architecture choice should carry through to its comparison.
        """
        self.config["models"]["lsno"]["core_width"] = 6
        parameters = self.load()["comparison"]["model_parameters"]["lsno"]
        self.assertEqual(parameters["core_width"], 6)

    def test_grid_is_derived_from_comparison_data(self):
        """This test aims to verify that the comparison leaves grid selection to the data.

        Test ID: CC29
        Given: An LSNO model with no grid override.
        When: Load a campaign configuration.
        Expect: The LSNO comparison parameters do not contain grid_size.
        Why: The runner must obtain the grid size from each selected case.
        """
        parameters = self.load()["comparison"]["model_parameters"]["lsno"]
        self.assertNotIn("grid_size", parameters)

    def test_automatic_shears_are_resolved_per_case(self):
        """This test aims to verify that comparison accepts an automatic shear schedule.

        Test ID: CC30
        Given: LSNO and SNO comparison settings with shears set to auto.
        When: Load the comparison settings.
        Expect: Both models receive the automatic schedule marker None.
        Why: Each case must choose its schedule using its own training grid.
        """
        self.config["models"]["lsno"]["shears"] = "auto"
        self.config["models"]["sno"]["shears"] = "auto"
        parameters = self.load()["comparison"]["model_parameters"]
        self.assertIsNone(parameters["lsno"]["shears"])
        self.assertIsNone(parameters["sno"]["shears"])

    def test_explicit_comparison_shears_are_preserved(self):
        """This test aims to verify that comparison keeps a user-supplied shear schedule.

        Test ID: CC31
        Given: An LSNO comparison with shear schedule [1, 2].
        When: Load the comparison settings.
        Expect: The LSNO schedule is [1, 2].
        Why: Users must be able to select directional scales explicitly.
        """
        self.config["models"]["lsno"]["shears"] = [1, 2]
        parameters = self.load()["comparison"]["model_parameters"]["lsno"]
        self.assertEqual(parameters["shears"], [1, 2])

    def test_automatic_warp_smoothing_is_selected(self):
        """This test aims to verify that automatic warp smoothing reaches the model.

        Test ID: CC32
        Given: LSNO settings with warp_sigma set to auto.
        When: Load the campaign settings.
        Expect: The resolved LSNO setting uses None for its automatic smoothing.
        Why: The model must derive its default smoothing from the actual grid.
        """
        self.config["models"]["lsno"]["warp_sigma"] = "auto"
        parameters = self.load()["comparison"]["model_parameters"]["lsno"]
        self.assertIsNone(parameters["warp_sigma"])

    def test_unknown_model_parameter_is_rejected(self):
        """This test aims to verify that misspelled model constructor parameters are rejected.

        Test ID: CC08
        Given: An FNO parameter named hidden_channnels.
        When: Load the comparison configuration.
        Expect: A TypeError identifies the FNO parameter section.
        Why: An architecture typo must not silently use a different model.
        """
        self.config["models"]["fno"] = {"hidden_channnels": 8}
        with self.assertRaisesRegex(TypeError, "models.fno"):
            self.load()

    def test_model_parameters_must_be_an_object(self):
        """This test aims to verify that model settings must be an object.

        Test ID: CC09
        Given: An FNO model whose settings are a list.
        When: Load the comparison configuration.
        Expect: A TypeError identifies models.fno.
        Why: Each model must have an explicit parameter object.
        """
        self.config["models"]["fno"] = []
        with self.assertRaisesRegex(TypeError, "models.fno"):
            self.load()

    def test_duplicate_models_are_rejected(self):
        """This test aims to verify that the same model cannot be selected twice.

        Test ID: CC10
        Given: A models object containing fno twice.
        When: Load the comparison configuration.
        Expect: A ValueError identifies the duplicate JSON key.
        Why: Duplicate names would collide in comparison results and run directories.
        """
        content = json.dumps(self.config)
        content = content.replace(json.dumps(self.config["models"]), '{"fno": {}, "fno": {}}', 1)
        self.path.write_text(content)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            load_comparison(self.path)

    def test_unknown_model_is_rejected(self):
        """This test aims to verify that comparison model names must be supported.

        Test ID: CC11
        Given: A comparison containing the misspelled model name snn.
        When: Load the comparison configuration.
        Expect: A ValueError identifies models.
        Why: A misspelling must not silently select another architecture.
        """
        self.config["models"] = {"snn": {}}
        with self.assertRaisesRegex(ValueError, "models"):
            self.load()

    def test_duplicate_folds_are_rejected(self):
        """This test aims to verify that the same fold cannot be selected twice.

        Test ID: CC12
        Given: A comparison selecting fold one twice.
        When: Load the comparison configuration.
        Expect: A ValueError identifies duplicate folds.
        Why: Each fold should produce one distinct set of model runs.
        """
        self.config["data"]["folds"] = [1, 1]
        with self.assertRaisesRegex(ValueError, "folds.*duplicates"):
            self.load()

    def test_out_of_range_fold_is_rejected(self):
        """This test aims to verify that comparison folds exist in the saved split.

        Test ID: CC13
        Given: A ten-fold split and requested fold ten.
        When: Load the comparison configuration.
        Expect: A ValueError identifies the out-of-range fold.
        Why: The runner must not use an undefined test membership.
        """
        self.config["data"]["folds"] = [10]
        with self.assertRaisesRegex(ValueError, "fold.*exceeds"):
            self.load()

    def test_invalid_trajectory_count_is_rejected(self):
        """This test aims to verify that the requested trajectory count is a positive integer.

        Test ID: CC14
        Given: Counts zero, negative one, true and one and a half.
        When: Load each comparison configuration.
        Expect: Each count raises a TypeError or ValueError naming trajectories_per_role.
        Why: The number of inspection images must be explicit and usable.
        """
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count):
                self.config["visualization"]["trajectories_per_role"] = count
                with self.assertRaisesRegex(
                    (TypeError, ValueError), "trajectories_per_role"
                ):
                    self.load()

    def test_single_run_loader_rejects_campaign(self):
        """This test aims to verify that the single-run loader rejects campaign settings.

        Test ID: CC15
        Given: A campaign configuration with a models section.
        When: Load it with the single-model experiment loader.
        Expect: A ValueError identifies the models section.
        Why: A worker must not silently ignore the requested model sequence.
        """
        self.path.write_text(json.dumps(self.config))
        with self.assertRaisesRegex(ValueError, "models"):
            load_experiment(self.path)

    def test_repeated_holdout_uses_repeat_count(self):
        """This test aims to verify that comparison folds use the repeated-holdout count.

        Test ID: CC17
        Given: Two holdout repeats and requested fold two.
        When: Load the comparison configuration.
        Expect: A ValueError identifies the out-of-range fold.
        Why: The number of saved holdout repeats determines the available roles.
        """
        self.config["data"]["split"] = {
            "policy": "repeated_holdout",
            "n_repeats": 2,
            "n_val_groups": 2,
            "n_test_groups": 2,
            "test_policy": "fixed",
            "seed": 43,
        }
        self.config["data"]["folds"] = [2]
        with self.assertRaisesRegex(ValueError, "fold.*exceeds"):
            self.load()

    def test_invalid_fold_type_is_rejected(self):
        """This test aims to verify that a comparison fold index is an integer.

        Test ID: CC18
        Given: A fold list containing true.
        When: Load the comparison configuration.
        Expect: A TypeError identifies data.folds.
        Why: A boolean must not silently select a numbered fold.
        """
        self.config["data"]["folds"] = [True]
        with self.assertRaisesRegex(TypeError, "data.folds"):
            self.load()

    def test_empty_models_are_rejected(self):
        """This test aims to verify that at least one model is selected.

        Test ID: CC19
        Given: An empty models object.
        When: Load the comparison configuration.
        Expect: A ValueError identifies models.
        Why: A comparison without models cannot produce predictions.
        """
        self.config["models"] = {}
        with self.assertRaisesRegex(ValueError, "models"):
            self.load()

    def test_empty_folds_are_rejected(self):
        """This test aims to verify that at least one fold is selected.

        Test ID: CC20
        Given: An empty fold list.
        When: Load the comparison configuration.
        Expect: A ValueError identifies data.folds.
        Why: A comparison needs a saved train, validation and test split.
        """
        self.config["data"]["folds"] = []
        with self.assertRaisesRegex(ValueError, "data.folds"):
            self.load()

    def test_root_derives_case_path_from_case_name(self):
        """This test aims to verify that a shared root defines each preparation directory.

        Test ID: CC21
        Given: A data root named results and a case named diffusion without a path.
        When: Load the comparison configuration.
        Expect: The preparation path resolves to results/diffusion beside the JSON file.
        Why: Users should specify one root instead of repeating a path for every case.
        """
        self.config["data"]["root"] = "results"
        del self.config["data"]["cases"][0]["path"]
        case = self.load()["experiment"]["data"]["cases"][0]
        self.assertEqual(Path(case["path"]), self.path.parent / "results" / "diffusion")

    def test_root_cannot_be_combined_with_case_path(self):
        """This test aims to verify that shared and individual paths cannot conflict.

        Test ID: CC22
        Given: A data root and an explicit path on a case.
        When: Load the comparison configuration.
        Expect: A ValueError identifies the conflicting path settings.
        Why: The preparation location must have one clear source.
        """
        self.config["data"]["root"] = "results"
        with self.assertRaisesRegex(ValueError, "case.path.*data.root"):
            self.load()

    def test_root_rejects_case_names_that_escape_the_root(self):
        """This test aims to verify that case names cannot escape a shared root.

        Test ID: CC23
        Given: A root named results and a case named ../escape.
        When: Load the comparison configuration.
        Expect: A ValueError identifies case.name.
        Why: A case must not write its data outside the requested root.
        """
        self.config["data"]["root"] = "results"
        case = self.config["data"]["cases"][0]
        del case["path"]
        case["name"] = "../escape"
        self.config["run"]["case"] = "../escape"
        with self.assertRaisesRegex(ValueError, "case.name"):
            self.load()

    def test_resolved_root_settings_can_be_loaded_as_a_single_run(self):
        """This test aims to verify that resolved case paths remain usable by model workers.

        Test ID: CC24
        Given: An experiment whose case path is derived from a shared root.
        When: Save the resolved experiment and load it as a single model run.
        Expect: The saved and reloaded preparation paths are equal.
        Why: Training workers must use the same directory as the comparison coordinator.
        """
        self.config["data"]["root"] = "results"
        del self.config["data"]["cases"][0]["path"]
        resolved = self.load()["experiment"]
        resolved["model"] = {
            "model": "lsno", "parameters": {"history": 10, "channels_per_frame": 1, "grid_size": 128}
        }
        self.path.write_text(json.dumps(resolved))
        reloaded = load_experiment(self.path)
        self.assertEqual(reloaded["data"]["cases"][0]["path"],
                         resolved["data"]["cases"][0]["path"])

    def test_loading_shared_root_does_not_create_directories(self):
        """This test aims to verify that resolving the shared root does not create it.

        Test ID: CC25
        Given: A shared root whose directory does not exist.
        When: Load the comparison configuration.
        Expect: The directory is still absent.
        Why: Inspecting settings should not start preparing an experiment.
        """
        self.config["data"]["root"] = "results"
        del self.config["data"]["cases"][0]["path"]
        self.load()
        self.assertFalse((self.path.parent / "results").exists())

    def test_root_rejects_a_case_symlink_leading_outside_it(self):
        """This test aims to verify that a case directory cannot resolve outside the shared root.

        Test ID: CC26
        Given: A case directory symlink that points outside the configured root.
        When: Load the comparison configuration.
        Expect: A ValueError identifies the case as outside data.root.
        Why: A shared root must contain the actual preparation directories.
        """
        root = self.path.parent / "results"
        outside = self.path.parent / "outside"
        root.mkdir()
        outside.mkdir()
        (root / "diffusion").symlink_to(outside, target_is_directory=True)
        self.config["data"]["root"] = str(root)
        del self.config["data"]["cases"][0]["path"]
        with self.assertRaisesRegex(ValueError, "inside data.root"):
            self.load()

    def test_shared_root_must_be_a_nonblank_string(self):
        """This test aims to verify that the shared root names a directory explicitly.

        Test ID: CC27
        Given: Empty, whitespace, null and numeric root values.
        When: Load each comparison configuration.
        Expect: A ValueError identifies data.root for each value.
        Why: An invalid root must not silently select the working directory.
        """
        del self.config["data"]["cases"][0]["path"]
        for value in ("", " ", None, 5):
            with self.subTest(root=value):
                self.config["data"]["root"] = value
                with self.assertRaisesRegex(ValueError, "data.root"):
                    self.load()


if __name__ == "__main__":
    unittest.main()
