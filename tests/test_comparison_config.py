"""Check the model and fold comparison configuration."""

import json
from pathlib import Path
import tempfile
import unittest

from operatorbench.experiment_config import load_comparison, load_experiment

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "unified_experiment.json"


class ComparisonConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "experiment.json"
        self.config = json.loads(EXAMPLE.read_text())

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

    def test_default_model_order(self):
        """This test aims to verify that comparison models default to LSNO, SNO, FNO.

        Test ID: CC01
        Given: An experiment without a comparison section.
        When: Load the comparison configuration.
        Expect: The model names are lsno, sno and fno in that order.
        Why: The requested default order must be explicit in the resolved settings.
        """
        self.assertEqual(self.load()["comparison"]["models"], ["lsno", "sno", "fno"])

    def test_default_folds_follow_selected_experiment_fold(self):
        """This test aims to verify that the default comparison uses the selected fold.

        Test ID: CC02
        Given: An experiment selecting fold three and no comparison section.
        When: Load the comparison configuration.
        Expect: The selected comparison folds contain only fold three.
        Why: A default comparison should use the experiment's explicit split.
        """
        self.config["data"]["fold"] = 3
        self.assertEqual(self.load()["comparison"]["folds"], [3])

    def test_default_trajectory_count_is_five(self):
        """This test aims to verify that the image count defaults to five trajectories per role.

        Test ID: CC03
        Given: An experiment without a comparison section.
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
        self.config["comparison"] = {"models": ["fno", "lsno"]}
        self.assertEqual(self.load()["comparison"]["models"], ["fno", "lsno"])

    def test_user_can_select_folds(self):
        """This test aims to verify that a comparison retains the requested folds.

        Test ID: CC05
        Given: A ten-fold split and comparison folds seven and two.
        When: Load the comparison configuration.
        Expect: The selected folds are seven and two in that order.
        Why: The comparison must use the saved memberships selected by the user.
        """
        self.config["comparison"] = {"folds": [7, 2]}
        self.assertEqual(self.load()["comparison"]["folds"], [7, 2])

    def test_user_can_choose_trajectory_count(self):
        """This test aims to verify that the image trajectory count is configurable.

        Test ID: CC06
        Given: A comparison requesting two trajectories per role.
        When: Load the comparison configuration.
        Expect: trajectories_per_role is two.
        Why: Users should be able to control the number of inspection images.
        """
        self.config["comparison"] = {"trajectories_per_role": 2}
        self.assertEqual(self.load()["comparison"]["trajectories_per_role"], 2)

    def test_model_parameters_are_kept_separately(self):
        """This test aims to verify that each selected model keeps its constructor overrides.

        Test ID: CC07
        Given: An FNO width of eight and an LSNO core width of six.
        When: Load the comparison configuration.
        Expect: Each override remains attached to its named model.
        Why: Architectures have different constructor settings.
        """
        self.config["comparison"] = {
            "model_parameters": {
                "fno": {"hidden_channels": 8},
                "lsno": {"core_width": 6},
            }
        }
        parameters = self.load()["comparison"]["model_parameters"]
        self.assertEqual(parameters["fno"], {"hidden_channels": 8})
        self.assertEqual(parameters["lsno"]["core_width"], 6)
        self.assertEqual(parameters["sno"], {})

    def test_existing_model_settings_are_used(self):
        """This test aims to verify that the comparison retains the experiment's model settings.

        Test ID: CC16
        Given: An LSNO experiment with grid size 128 and six explicit shear levels.
        When: Load the comparison with no LSNO override.
        Expect: The comparison's LSNO parameters include that grid and shear schedule.
        Why: Selecting several models must not discard the existing model configuration.
        """
        parameters = self.load()["comparison"]["model_parameters"]["lsno"]
        self.assertEqual(parameters["grid_size"], 128)
        self.assertEqual(parameters["shears"], [1, 1, 2, 2, 4, 4])

    def test_unknown_model_parameter_is_rejected(self):
        """This test aims to verify that misspelled model constructor parameters are rejected.

        Test ID: CC08
        Given: An FNO parameter named hidden_channnels.
        When: Load the comparison configuration.
        Expect: A TypeError identifies the FNO parameter section.
        Why: An architecture typo must not silently use a different model.
        """
        self.config["comparison"] = {
            "model_parameters": {"fno": {"hidden_channnels": 8}}
        }
        with self.assertRaisesRegex(TypeError, "comparison.model_parameters.fno"):
            self.load()

    def test_parameters_for_unselected_model_are_rejected(self):
        """This test aims to verify that overrides belong to a selected model.

        Test ID: CC09
        Given: A comparison selecting FNO with an LSNO parameter override.
        When: Load the comparison configuration.
        Expect: A ValueError identifies model_parameters.
        Why: Unused settings must not silently give a false impression of the run.
        """
        self.config["comparison"] = {
            "models": ["fno"],
            "model_parameters": {"lsno": {}},
        }
        with self.assertRaisesRegex(ValueError, "model_parameters"):
            self.load()

    def test_duplicate_models_are_rejected(self):
        """This test aims to verify that the same model cannot be selected twice.

        Test ID: CC10
        Given: A comparison model list containing fno twice.
        When: Load the comparison configuration.
        Expect: A ValueError identifies duplicate models.
        Why: Duplicate names would collide in comparison results and run directories.
        """
        self.config["comparison"] = {"models": ["fno", "fno"]}
        with self.assertRaisesRegex(ValueError, "models.*duplicates"):
            self.load()

    def test_unknown_model_is_rejected(self):
        """This test aims to verify that comparison model names must be supported.

        Test ID: CC11
        Given: A comparison containing the misspelled model name snn.
        When: Load the comparison configuration.
        Expect: A ValueError identifies comparison.models.
        Why: A misspelling must not silently select another architecture.
        """
        self.config["comparison"] = {"models": ["snn"]}
        with self.assertRaisesRegex(ValueError, "comparison.models"):
            self.load()

    def test_duplicate_folds_are_rejected(self):
        """This test aims to verify that the same fold cannot be selected twice.

        Test ID: CC12
        Given: A comparison selecting fold one twice.
        When: Load the comparison configuration.
        Expect: A ValueError identifies duplicate folds.
        Why: Each fold should produce one distinct set of model runs.
        """
        self.config["comparison"] = {"folds": [1, 1]}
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
        self.config["comparison"] = {"folds": [10]}
        with self.assertRaisesRegex(ValueError, "comparison.folds.*exceeds"):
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
                self.config["comparison"] = {"trajectories_per_role": count}
                with self.assertRaisesRegex(
                    (TypeError, ValueError), "trajectories_per_role"
                ):
                    self.load()

    def test_single_run_loader_rejects_comparison_section(self):
        """This test aims to verify that the single-run loader rejects comparison settings.

        Test ID: CC15
        Given: An experiment file with a comparison section.
        When: Load it with the single-model experiment loader.
        Expect: A ValueError identifies the comparison section.
        Why: The current runner must not silently ignore the requested model sequence.
        """
        self.config["comparison"] = {"models": ["fno"]}
        self.path.write_text(json.dumps(self.config))
        with self.assertRaisesRegex(ValueError, "comparison"):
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
        self.config["comparison"] = {"folds": [2]}
        with self.assertRaisesRegex(ValueError, "comparison.folds.*exceeds"):
            self.load()

    def test_invalid_fold_type_is_rejected(self):
        """This test aims to verify that a comparison fold index is an integer.

        Test ID: CC18
        Given: A fold list containing true.
        When: Load the comparison configuration.
        Expect: A TypeError identifies comparison.folds.
        Why: A boolean must not silently select a numbered fold.
        """
        self.config["comparison"] = {"folds": [True]}
        with self.assertRaisesRegex(TypeError, "comparison.folds"):
            self.load()

    def test_empty_models_are_rejected(self):
        """This test aims to verify that at least one model is selected.

        Test ID: CC19
        Given: An empty model list.
        When: Load the comparison configuration.
        Expect: A ValueError identifies comparison.models.
        Why: A comparison without models cannot produce predictions.
        """
        self.config["comparison"] = {"models": []}
        with self.assertRaisesRegex(ValueError, "comparison.models"):
            self.load()

    def test_empty_folds_are_rejected(self):
        """This test aims to verify that at least one fold is selected.

        Test ID: CC20
        Given: An empty fold list.
        When: Load the comparison configuration.
        Expect: A ValueError identifies comparison.folds.
        Why: A comparison needs a saved train, validation and test split.
        """
        self.config["comparison"] = {"folds": []}
        with self.assertRaisesRegex(ValueError, "comparison.folds"):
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
