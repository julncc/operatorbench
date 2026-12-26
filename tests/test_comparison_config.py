"""Check the model and fold comparison configuration."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from operatorbench.experiments.experiment_config import load_comparison, load_experiment

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "all_experiments.json"


class ComparisonConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "experiment.json"
        self.config = json.loads(EXAMPLE.read_text())
        case = next(
            case
            for case in self.config["data"]["cases"]
            if case["name"] == "diffusion_isotropic"
        )
        case["name"] = "diffusion"
        case["artifact_path"] = "../runs/diffusion-data"
        self.config["data"]["cases"] = [case]
        self.config["data"]["cases"][0]["split"]["n_splits"] = 10
        self.config["data"]["cases"][0]["folds"] = [0]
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
        Expect: The resolved run selects the first declared case, diffusion.
        Why: Worker settings must identify the case even when the input uses the default.
        """
        del self.config["run"]["case"]
        self.assertEqual(self.load()["experiment"]["run"]["case"], "diffusion")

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
        Given: An experiment selecting fold three in its case.folds.
        When: Load the comparison configuration.
        Expect: The selected comparison folds contain only fold three.
        Why: The comparison must use the experiment's explicit split.
        """
        self.config["data"]["cases"][0]["folds"] = [3]
        self.assertEqual(self.load()["experiment"]["data"]["cases"][0]["folds"], [3])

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
        self.config["data"]["cases"][0]["folds"] = [7, 2]
        self.assertEqual(self.load()["experiment"]["data"]["cases"][0]["folds"], [7, 2])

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
        content = content.replace(
            json.dumps(self.config["models"]), '{"fno": {}, "fno": {}}', 1
        )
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
        self.config["data"]["cases"][0]["folds"] = [1, 1]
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
        self.config["data"]["cases"][0]["folds"] = [10]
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
        self.config["data"]["cases"][0]["split"] = {
            "policy": "repeated_holdout",
            "n_repeats": 2,
            "n_val_groups": 2,
            "n_test_groups": 2,
            "test_policy": "fixed",
            "seed": 43,
        }
        self.config["data"]["cases"][0]["folds"] = [2]
        with self.assertRaisesRegex(ValueError, "fold.*exceeds"):
            self.load()

    def test_invalid_fold_type_is_rejected(self):
        """This test aims to verify that a comparison fold index is an integer.

        Test ID: CC18
        Given: A fold list containing true.
        When: Load the comparison configuration.
        Expect: A TypeError identifies the case folds.
        Why: A boolean must not silently select a numbered fold.
        """
        self.config["data"]["cases"][0]["folds"] = [True]
        with self.assertRaisesRegex(TypeError, "folds"):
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
        Expect: A ValueError identifies the case folds.
        Why: A comparison needs a saved train, validation and test split.
        """
        self.config["data"]["cases"][0]["folds"] = []
        with self.assertRaisesRegex(ValueError, "folds"):
            self.load()

    def test_artifact_path_resolves_relative_to_config(self):
        """This test aims to verify that a case artifact path is resolved from the JSON directory.

        Test ID: CC21
        Given: A case with artifact_path results/diffusion.
        When: Load the comparison configuration.
        Expect: Its artifact path is the absolute results/diffusion path beside the JSON file.
        Why: Launching from another directory must not change experiment storage.
        """
        self.config["data"]["cases"][0]["artifact_path"] = "results/diffusion"
        case = self.load()["experiment"]["data"]["cases"][0]
        self.assertEqual(
            Path(case["artifact_path"]), self.path.parent / "results" / "diffusion"
        )

    def test_removed_shared_root_is_rejected(self):
        """This test aims to verify that removed data.root shorthand is rejected.

        Test ID: CC22
        Given: Canonical per-case paths plus a data.root value.
        When: Load the comparison configuration.
        Expect: A ValueError identifies the unknown root setting.
        Why: Paths must have one explicit per-case declaration.
        """
        self.config["data"]["root"] = "results"
        with self.assertRaisesRegex(ValueError, "unknown keys.*root"):
            self.load()

    def test_missing_artifact_path_is_rejected(self):
        """This test aims to verify that each case explicitly declares its artifact directory.

        Test ID: CC23
        Given: A case missing artifact_path.
        When: Load the comparison configuration.
        Expect: A ValueError identifies the missing artifact_path.
        Why: A case name does not imply an output directory.
        """
        del self.config["data"]["cases"][0]["artifact_path"]
        with self.assertRaisesRegex(ValueError, "artifact_path"):
            self.load()

    def test_resolved_settings_can_be_loaded_as_a_single_run(self):
        """This test aims to verify that resolved campaign cases remain usable by model workers.

        Test ID: CC24
        Given: A campaign with an explicit artifact directory.
        When: Add a resolved model, save the experiment and load it as a single run.
        Expect: The reloaded case declarations equal the original resolved declarations.
        Why: Workers must use the coordinator's sources, paths, tasks and selected folds.
        """
        resolved = self.load()["experiment"]
        resolved["model"] = {
            "model": "lsno",
            "parameters": {"history": 10, "channels_per_frame": 1, "grid_size": 128},
        }
        self.path.write_text(json.dumps(resolved))
        reloaded = load_experiment(self.path)
        self.assertEqual(reloaded["data"], resolved["data"])

    def test_loading_does_not_create_artifact_directories(self):
        """This test aims to verify that resolving an artifact path creates no directories.

        Test ID: CC25
        Given: A case whose artifact directory does not exist.
        When: Load the comparison configuration.
        Expect: The directory is still absent.
        Why: Inspecting settings should not start preparing an experiment.
        """
        self.config["data"]["cases"][0]["artifact_path"] = "results/diffusion"
        self.load()
        self.assertFalse((self.path.parent / "results").exists())

    def test_artifact_path_aliases_are_rejected(self):
        """This test aims to verify that symlink aliases cannot give two cases the same outputs.

        Test ID: CC26
        Given: Two case paths resolving to the same directory through a symlink.
        When: Load the comparison configuration.
        Expect: A ValueError identifies non-distinct artifact paths.
        Why: Separate cases must not overwrite each other's saved membership or runs.
        """
        destination = self.path.parent / "destination"
        destination.mkdir()
        alias = self.path.parent / "alias"
        alias.symlink_to(destination, target_is_directory=True)
        case = self.config["data"]["cases"][0]
        case["artifact_path"] = str(destination)
        other = deepcopy(case)
        other.update(name="other", artifact_path=str(alias))
        self.config["data"]["cases"].append(other)
        with self.assertRaisesRegex(ValueError, "artifact paths must be distinct"):
            self.load()

    def test_artifact_path_must_be_nonblank(self):
        """This test aims to verify that artifact_path names a directory explicitly.

        Test ID: CC27
        Given: Empty and whitespace artifact paths.
        When: Load each comparison configuration.
        Expect: A ValueError identifies artifact_path for each value.
        Why: A blank path must not silently select the configuration directory.
        """
        for value in ("", " "):
            with self.subTest(artifact_path=value):
                self.config["data"]["cases"][0]["artifact_path"] = value
                with self.assertRaisesRegex(ValueError, "artifact_path"):
                    self.load()

    def test_each_case_retains_its_own_fold_selection(self):
        """This test aims to verify that comparison membership selections remain per case.

        Test ID: CC33
        Given: Two generated cases selecting folds [7, 2] and [4, 1] respectively.
        When: Load the campaign configuration.
        Expect: Both ordered selections remain intact and comparison has no global folds.
        Why: Different scientific cases may require different saved assignments.
        """
        first = self.config["data"]["cases"][0]
        first["folds"] = [7, 2]
        second = deepcopy(first)
        second.update(name="second", artifact_path="runs/second", folds=[4, 1])
        self.config["data"]["cases"].append(second)
        plan = self.load()
        self.assertEqual(
            [case["folds"] for case in plan["experiment"]["data"]["cases"]],
            [[7, 2], [4, 1]],
        )
        self.assertNotIn("folds", plan["comparison"])

    def test_mixed_generated_and_official_cases_keep_distinct_membership_policies(self):
        """This test aims to verify that generated and official assignments coexist in one campaign.

        Test ID: CC34
        Given: A generated case with folds [3, 1] and a Well case with official fold zero.
        When: Select Well by index with transport pretraining enabled or disabled.
        Expect: The run selects Well fold zero while both cases retain their own policies.
        Why: Adding a benchmark must not resample its official membership or remove generated experiments.
        """
        self.config["data"]["cases"][0]["folds"] = [3, 1]
        self.config["data"]["cases"].append(
            {
                "name": "well",
                "artifact_path": "runs/well",
                "source": {
                    "kind": "external",
                    "provider": "the_well",
                    "source_id": "well",
                    "dataset_id": "release-a",
                    "dataset_name": "helmholtz_staircase",
                    "data_path": "raw/well",
                },
                "split": {"policy": "official"},
                "folds": [0],
                "task": {"fields": ["pressure"], "history": 2, "frames": 4},
            }
        )
        for enabled in (False, True):
            with self.subTest(pretraining=enabled):
                self.config["pretraining"]["enabled"] = enabled
                self.path.write_text(json.dumps(self.config))
                plan = load_comparison(self.path, case_index=1)
                experiment = plan["experiment"]
                self.assertEqual(
                    (experiment["run"]["case"], experiment["run"]["fold"]), ("well", 0)
                )
                self.assertEqual(
                    [case["split"]["policy"] for case in experiment["data"]["cases"]],
                    ["group_kfold", "official"],
                )
                self.assertEqual(experiment["pretraining"]["enabled"], enabled)

    def test_global_fold_selection_is_rejected(self):
        """This test aims to verify that campaigns reject removed global fold settings.

        Test ID: CC35
        Given: Canonical per-case memberships plus data.folds.
        When: Load the campaign configuration.
        Expect: A ValueError identifies the unknown global folds setting.
        Why: Fold intent must have one authoritative per-case declaration.
        """
        self.config["data"]["folds"] = [0]
        with self.assertRaisesRegex(ValueError, "unknown keys.*folds"):
            self.load()


if __name__ == "__main__":
    unittest.main()
