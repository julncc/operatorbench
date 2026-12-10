"""Check the complete generated-data experiment configuration."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from datum.config import GeneratedSourceConfig
from datum.records import RecordRef
from datum.sources.generated import generate
from datum.splits import make_split_plan
from operatorbench.data import CaseData, RoleData, load_case
from operatorbench.experiment_config import load_comparison
from operatorbench.runner import (
    _comparison_model_settings,
    _joint_module,
    _model,
    _pretraining_module,
    _same_comparison_plan,
    run_all_comparisons,
    run_comparison,
)

CONFIG = Path(__file__).resolve().parents[1] / "examples" / "all_experiments.json"


class AllExperimentsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load_comparison(CONFIG)
        cls.cases = cls.plan["experiment"]["data"]["cases"]

    def test_campaign_uses_mse_for_training(self):
        """This test aims to verify that the campaign selects MSE for training.

        Test ID: AE19
        Given: The all-experiments configuration.
        When: Load its resolved training settings.
        Expect: The selected loss is mse.
        Why: This diagnostic run must not optimize the relative L2 objective.
        """
        self.assertEqual(self.plan["experiment"]["training"]["loss"], "mse")

    def test_comparison_declares_each_model_architecture(self):
        """This test aims to verify that the campaign declares each model's settings.

        Test ID: AE23
        Given: The all-experiments configuration.
        When: Inspect its comparison model parameters.
        Expect: LSNO, SNO and FNO each have explicit architecture settings.
        Why: Readers must be able to find each model's configurable settings in one place.
        """
        raw = json.loads(CONFIG.read_text())
        parameters = raw["models"]
        self.assertEqual(set(parameters), {"lsno", "sno", "fno"})
        self.assertEqual(parameters["lsno"]["shears"], "auto")
        self.assertEqual(parameters["sno"]["shears"], "auto")
        self.assertEqual(parameters["fno"]["n_modes"], [24, 22])

    def test_campaign_has_one_model_section_and_data_folds(self):
        """This test aims to verify that the campaign declares models and folds once.

        Test ID: AE24
        Given: The all-experiments JSON configuration.
        When: Inspect its top-level sections and data settings.
        Expect: Models are in models, folds are in data.folds, and model and comparison are absent.
        Why: The configuration should have one clear place for each choice.
        """
        raw = json.loads(CONFIG.read_text())
        self.assertEqual(list(raw["models"]), ["lsno", "sno", "fno"])
        self.assertEqual(raw["data"]["folds"], [0, 1, 2, 3, 4])
        self.assertNotIn("model", raw)
        self.assertNotIn("comparison", raw)

    def test_resume_accepts_equivalent_older_plan(self):
        """This test aims to verify that an equivalent older plan can resume.

        Test ID: AE25
        Given: A saved plan with the earlier base-model section and equivalent resolved models.
        When: Compare it with the current campaign plan for a 64-point case.
        Expect: The plans match after resolving all model settings.
        Why: Reorganizing the configuration must not prevent an unchanged run from resuming.
        """
        current = deepcopy(self.plan)
        saved = deepcopy(current)
        saved["experiment"]["model"] = {
            "model": "lsno", "parameters": {"history": 10, "grid_size": 128}
        }
        saved["comparison"]["model_parameters"]["lsno"]["grid_size"] = None
        values = torch.empty((1, 11, 64, 64, 1), dtype=torch.float32)
        role = RoleData(values, ("record",), ("group",), ("source",))
        case = CaseData("case", Path("/tmp/case"), 0, role, role, role, np.arange(11), 10)
        with patch("operatorbench.runner._model"):
            self.assertTrue(_same_comparison_plan(saved, current, case))

    def test_resume_rejects_a_changed_model_architecture(self):
        """This test aims to verify that resume rejects a changed model architecture.

        Test ID: AE26
        Given: A saved plan with a different LSNO core width.
        When: Compare it with the current campaign plan for a 64-point case.
        Expect: The plans do not match.
        Why: A checkpoint must not be resumed with a different architecture.
        """
        current = deepcopy(self.plan)
        saved = deepcopy(current)
        saved["comparison"]["model_parameters"]["lsno"]["core_width"] = 11
        values = torch.empty((1, 11, 64, 64, 1), dtype=torch.float32)
        role = RoleData(values, ("record",), ("group",), ("source",))
        case = CaseData("case", Path("/tmp/case"), 0, role, role, role, np.arange(11), 10)
        with patch("operatorbench.runner._model"):
            self.assertFalse(_same_comparison_plan(saved, current, case))

    def test_loss_setting_reaches_joint_training(self):
        """This test aims to verify that the runner passes the selected loss to joint training.

        Test ID: AE20
        Given: Experiment settings selecting either mse or relative_l2.
        When: Construct the joint-training module for each selection.
        Expect: The constructor receives the selected loss.
        Why: Changing the configuration must change the objective used in joint training.
        """
        for loss in ("mse", "relative_l2"):
            with self.subTest(loss=loss), patch("operatorbench.runner.RolloutTraining") as constructor:
                settings = deepcopy(self.plan["experiment"])
                settings["training"]["loss"] = loss
                _joint_module(settings, object())
                self.assertEqual(constructor.call_args.kwargs["loss"], loss)

    def test_loss_setting_reaches_transport_pretraining(self):
        """This test aims to verify that the runner passes the selected loss to pretraining.

        Test ID: AE21
        Given: Experiment settings selecting either mse or relative_l2.
        When: Construct the transport-pretraining module for each selection.
        Expect: The constructor receives the selected loss.
        Why: The diagnostic must also remove relative L2 from transport pretraining.
        """
        for loss in ("mse", "relative_l2"):
            with self.subTest(loss=loss), patch("operatorbench.runner.TransportPretraining") as constructor:
                settings = deepcopy(self.plan["experiment"])
                settings["training"]["loss"] = loss
                _pretraining_module(settings, object())
                self.assertEqual(constructor.call_args.kwargs["loss"], loss)

    def test_campaign_does_not_select_a_single_case(self):
        """This test aims to verify that the campaign does not require a problem selection.

        Test ID: AE14
        Given: The all-experiments configuration.
        When: Read its run settings.
        Expect: The configuration has no case field.
        Why: Every configured problem should be included by default.
        """
        config = json.loads(CONFIG.read_text())
        self.assertNotIn("case", config["run"])

    def test_campaign_schedules_all_sixteen_cases(self):
        """This test aims to verify that the complete campaign schedules every problem.

        Test ID: AE15
        Given: The all-experiments configuration with CPU execution for the scheduling check.
        When: Start the campaign without a case index.
        Expect: Each of the sixteen case indices is passed to the comparison runner.
        Why: No problem should be omitted from the configured campaign.
        """
        with tempfile.TemporaryDirectory() as directory:
            config = json.loads(CONFIG.read_text())
            config["data"]["root"] = str(Path(directory) / "runs")
            config["execution"].update({"accelerator": "cpu", "devices": 1, "strategy": "auto"})
            path = Path(directory) / "experiment.json"
            path.write_text(json.dumps(config))
            with patch("operatorbench.runner.run_comparison", return_value=Path("output")) as run:
                run_all_comparisons(path)
        self.assertEqual([call.args[1] for call in run.call_args_list], list(range(16)))

    def test_all_generated_problem_variants_are_present(self):
        """This test aims to verify that the configuration includes every planned generated variant.

        Test ID: AE01
        Given: The requested diffusion, wave, advection, Burgers, Navier-Stokes and Euler variants.
        When: Read the complete configuration.
        Expect: All sixteen named cases appear once with distinct preparation paths.
        Why: Each requested problem must be addressable as a separate array job.
        """
        expected = {
            "turbulence", "navier_stokes", "euler_vortex_patches", "burgers_inviscid",
            "burgers_viscous", "polygonal_shocks", "spiral_shocks", "sheared_stripes",
            "diffusion_isotropic", "diffusion_anisotropic", "wave_isotropic",
            "wave_anisotropic", "advection_fourier", "advection_bent_ridge",
            "advection_anisotropic_ridge",
            "forced_navier_stokes",
        }
        self.assertEqual({case["name"] for case in self.cases}, expected)
        self.assertEqual(len({case["path"] for case in self.cases}), len(expected))

    def test_each_case_uses_requested_trajectory_count_and_observations(self):
        """This test aims to verify that every case requests the same trajectory and time settings.

        Test ID: AE02
        Given: The complete generated-data configuration.
        When: Read the source settings of each case.
        Expect: Each requests 1,280 trajectories and 50 frames.
        Why: All comparisons must use the requested sample count and frame count.
        """
        for case in self.cases:
            with self.subTest(case=case["name"]):
                source = case["source"]
                self.assertEqual(source["n_records"], 1280)
                self.assertEqual(source["parameters"]["T"], 50)

    def test_forced_flow_uses_reference_generation_settings(self):
        """This test aims to verify that the forced-flow case specifies its numerical recipe.

        Test ID: AE16
        Given: The appended forced_navier_stokes campaign case.
        When: Inspect the source parameters.
        Expect: It uses a 256-point solve grid, 64-point output, unit observations and 1e-4 integration steps.
        Why: A data comparison needs the intended grid and time scales to be explicit.
        """
        source = self.cases[15]["source"]
        self.assertEqual(source["problem"], "forced_navier_stokes")
        params = source["parameters"]
        self.assertEqual((params["solve_N"], params["N"]), (256, 64))
        self.assertEqual((params["dt"], params["solver_dt"]), (1.0, 0.0001))
        self.assertEqual(params["nu"], 0.001)
        self.assertEqual(params["max_steps"], 500000)

    def test_forced_flow_observations_begin_at_one(self):
        """This test aims to verify that the forced-flow case starts observations at time one.

        Test ID: AE18
        Given: The forced-flow case with a small grid and a shorter integration run.
        When: Generate two observations at the configured interval of one.
        Expect: Their physical times are one and two.
        Why: This recipe starts after one observation interval, not at time zero.
        """
        source = deepcopy(self.cases[15]["source"])
        source["n_records"] = 1
        source["parameters"].update(N=8, solve_N=8, T=2, solver_dt=0.1)
        record = generate(GeneratedSourceConfig(**source))[0]
        np.testing.assert_array_equal(record.fields["state"].times, [1.0, 2.0])

    def test_forced_flow_case_prepares_disjoint_trajectories(self):
        """This test aims to verify that load_case prepares the configured forced-flow source.

        Test ID: AE17
        Given: The forced-flow case reduced to ten trajectories on an eight-point grid.
        When: Prepare it through the training data API using five folds.
        Expect: Train, validation and test contain six, two and two disjoint groups.
        Why: Training must consume generated trajectories without leaking their groups.
        """
        with tempfile.TemporaryDirectory() as directory:
            case = deepcopy(self.cases[15])
            case["path"] = str(Path(directory) / "forced-flow")
            case["source"]["n_records"] = 10
            case["source"]["parameters"].update(
                N=8, solve_N=8, T=12, dt=0.1, solver_dt=0.05, max_steps=100
            )
            config = {
                "data": {
                    "workers": 1, "fold": 0,
                    "split": {"policy": "group_kfold", "n_splits": 5, "seed": 43},
                    "cases": [case],
                },
                "rollout": {"history": 10, "frames": 12},
            }
            path = Path(directory) / "experiment.json"
            path.write_text(json.dumps(config))
            prepared = load_case(path, "forced_navier_stokes")
            train, val, test = (set(role.group_ids) for role in (prepared.train, prepared.val, prepared.test))
            self.assertEqual((len(train), len(val), len(test)), (6, 2, 2))
            self.assertTrue(train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test))

    def test_each_case_can_generate_its_declared_field(self):
        """This test aims to verify that every configured problem can generate its declared field.

        Test ID: AE03
        Given: Each case's settings with one record and two frames, using a small forced-flow grid.
        When: Generate a trajectory using Datum.
        Expect: The declared field is finite and has the configured grid and expected channels.
        Why: A case with incompatible solver settings must fail before a large array job.
        """
        for case in self.cases:
            with self.subTest(case=case["name"]):
                source = deepcopy(case["source"])
                source["n_records"] = 1
                source["parameters"]["T"] = 2
                if source["problem"] == "forced_navier_stokes":
                    source["parameters"].update(N=8, solve_N=8, dt=0.1, solver_dt=0.05)
                records = generate(GeneratedSourceConfig(**source), workers=1)
                field = records[0].fields[case["field"]]
                size = source["parameters"]["N"]
                channels = 2 if source["problem"] == "controlled_wave" else 1
                self.assertEqual(field.values.shape, (2, channels, size, size))
                self.assertTrue(np.isfinite(field.values).all())

    def test_generated_observation_times_match_configuration(self):
        """This test aims to verify that every case records observations at the configured interval.

        Test ID: AE09
        Given: The original cases' numerical settings, with one record and two frames.
        When: Generate a trajectory using Datum.
        Expect: Its observation times are zero and 0.01.
        Why: Forecast steps must correspond to the requested physical time interval.
        """
        for case in self.cases:
            if case["source"]["problem"] == "forced_navier_stokes":
                continue
            with self.subTest(case=case["name"]):
                source = deepcopy(case["source"])
                source["n_records"] = 1
                source["parameters"]["T"] = 2
                records = generate(GeneratedSourceConfig(**source), workers=1)
                field = records[0].fields[case["field"]]
                np.testing.assert_allclose(field.coordinates["time"], [0.0, 0.01])

    def test_model_dimensions_follow_each_data_shape(self):
        """This test aims to verify that all models fit scalar, wave and ridge data dimensions.

        Test ID: AE04
        Given: Scalar 64, scalar 128, two-channel 128 and scalar 256 grids.
        When: Resolve and construct each configured model for each data shape.
        Expect: Model input channels, output channels and shearlet grids match the data.
        Why: A shared campaign must handle both wave channels and the larger ridge grid.
        """
        settings = self.plan["experiment"]
        comparison = self.plan["comparison"]
        for size, channels in ((64, 1), (128, 1), (128, 2), (256, 1)):
            values = torch.empty((1, 11, size, size, channels), dtype=torch.float32)
            role = RoleData(values, ("record",), ("group",), ("source",))
            case = CaseData("case", Path("/tmp/case"), 0, role, role, role, np.arange(11), 10)
            for name in comparison["models"]:
                with self.subTest(size=size, channels=channels, model=name):
                    model = _comparison_model_settings(settings, comparison, case, name)["model"]
                    params = model["parameters"]
                    if name == "fno":
                        self.assertEqual(params["in_channels"], 10 * channels)
                        self.assertEqual(params["out_channels"], channels)
                    else:
                        self.assertEqual(params["channels_per_frame"], channels)
                        self.assertEqual(params["grid_size"], size)
                        self.assertEqual(params["train_grid_size"], size)

    def test_automatic_shears_follow_each_case_grid(self):
        """This test aims to verify that comparison shear schedules follow each case grid.

        Test ID: AE22
        Given: Scalar 64, 128 and 256 grids with automatic shear schedules.
        When: Resolve LSNO and SNO for each grid.
        Expect: The 64 and 128 grids use six levels and the 256 grid uses seven.
        Why: A shared configuration must not reuse the base model's grid schedule.
        """
        settings = self.plan["experiment"]
        comparison = self.plan["comparison"]
        for size in (64, 128, 256):
            values = torch.empty((1, 11, size, size, 1), dtype=torch.float32)
            role = RoleData(values, ("record",), ("group",), ("source",))
            case = CaseData("case", Path("/tmp/case"), 0, role, role, role, np.arange(11), 10)
            for name in ("lsno", "sno"):
                with self.subTest(size=size, model=name):
                    params = _comparison_model_settings(settings, comparison, case, name)["model"]["parameters"]
                    expected = [1, 1, 2, 2, 4, 4] + ([8] if size > 128 else [])
                    self.assertEqual(params["shears"], expected)

    def test_models_predict_for_each_distinct_data_shape(self):
        """This test aims to verify that each model predicts the configured field dimensions.

        Test ID: AE07
        Given: Ten-frame histories on scalar 64, scalar 128, two-channel 128 and scalar 256 grids.
        When: Run one forward pass of each configured model for each data shape.
        Expect: Each prediction has the corresponding channel and spatial dimensions.
        Why: Correct constructor settings must also produce fields matching the target.
        """
        settings = self.plan["experiment"]
        comparison = self.plan["comparison"]
        for size, channels in ((64, 1), (128, 1), (128, 2), (256, 1)):
            values = torch.empty((1, 11, size, size, channels), dtype=torch.float32)
            role = RoleData(values, ("record",), ("group",), ("source",))
            case = CaseData("case", Path("/tmp/case"), 0, role, role, role, np.arange(11), 10)
            for name in comparison["models"]:
                with self.subTest(size=size, channels=channels, model=name):
                    resolved = _comparison_model_settings(settings, comparison, case, name)
                    model = _model(resolved, case).eval()
                    with torch.inference_mode():
                        output = model(torch.zeros((1, 10 * channels, size, size)))
                    prediction = output[0] if isinstance(output, tuple) else output
                    self.assertEqual(prediction.shape, (1, channels, size, size))
                    self.assertTrue(torch.isfinite(prediction).all())

    def test_split_has_requested_disjoint_counts(self):
        """This test aims to verify that the configured group split has the requested role sizes.

        Test ID: AE05
        Given: 1,280 independent trajectory groups and the configured five-fold split.
        When: Build the split without generating fields.
        Expect: Each fold has 768 train, 256 validation and 256 test records with no overlap.
        Why: Trajectory roles must stay disjoint and divide evenly across eight GPUs.
        """
        split = self.plan["experiment"]["data"]["split"]
        records = [RecordRef(str(index), str(index)) for index in range(1280)]
        plan = make_split_plan(records, n_splits=split["n_splits"], seed=split["seed"])
        self.assertEqual(len(plan.folds), 5)
        for fold in plan.folds:
            with self.subTest(fold=fold.index):
                self.assertEqual((len(fold.train), len(fold.val), len(fold.test)), (768, 256, 256))
                train = {record.group_id for record in fold.train}
                val = {record.group_id for record in fold.val}
                test = {record.group_id for record in fold.test}
                self.assertTrue(train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test))

    def test_execution_settings_match_the_requested_hardware(self):
        """This test aims to verify that the campaign requests the specified GPUs and worker counts.

        Test ID: AE06
        Given: The complete experiment configuration.
        When: Read its execution and generation settings.
        Expect: It requests eight GPUs, four loading workers per process and 52 generation workers.
        Why: Generation and model training must use the intended server resources.
        """
        experiment = self.plan["experiment"]
        self.assertEqual(experiment["execution"]["accelerator"], "gpu")
        self.assertEqual(experiment["execution"]["devices"], 8)
        self.assertEqual(experiment["execution"]["workers"], 4)
        self.assertEqual(experiment["data"]["workers"], 52)

    def test_comparison_uses_the_requested_models_and_image_count(self):
        """This test aims to verify that the campaign selects the requested model comparison.

        Test ID: AE10
        Given: The complete experiment configuration.
        When: Read its comparison settings.
        Expect: LSNO, SNO and FNO run in order with five inspection trajectories per role.
        Why: Each case must produce the requested model and trajectory comparisons.
        """
        comparison = self.plan["comparison"]
        self.assertEqual(comparison["models"], ["lsno", "sno", "fno"])
        self.assertEqual(comparison["trajectories_per_role"], 5)

    def test_comparison_selects_all_five_folds(self):
        """This test aims to verify that the comparison selects every configured fold.

        Test ID: AE12
        Given: The complete experiment configuration with five group folds.
        When: Read the resolved comparison settings.
        Expect: The selected folds are zero, one, two, three and four in order.
        Why: Every fold must get its own trained models and test comparison.
        """
        self.assertEqual(self.plan["comparison"]["folds"], [0, 1, 2, 3, 4])

    def test_all_case_directories_use_the_shared_root(self):
        """This test aims to verify that every case directory is named under one shared root.

        Test ID: AE13
        Given: The all-experiments configuration and its shared data root.
        When: Load the comparison settings.
        Expect: Each preparation path is the resolved root followed by its case name.
        Why: Data, model runs and comparison artifacts should be organized by problem.
        """
        raw = json.loads(CONFIG.read_text())
        root = (CONFIG.parent / raw["data"]["root"]).resolve()
        for case in self.cases:
            with self.subTest(case=case["name"]):
                self.assertEqual(Path(case["path"]), root / case["name"])

    def test_campaign_uses_the_requested_training_duration(self):
        """This test aims to verify that each model uses the requested training duration.

        Test ID: AE11
        Given: The complete experiment configuration.
        When: Read its training and pretraining settings.
        Expect: Joint training uses 500 epochs and LSNO pretraining uses 50 epochs.
        Why: The campaign must preserve the configured full training protocol.
        """
        experiment = self.plan["experiment"]
        self.assertEqual(experiment["training"]["epochs"], 500)
        self.assertTrue(experiment["pretraining"]["enabled"])
        self.assertEqual(experiment["pretraining"]["epochs"], 50)

    def test_two_channel_case_trains_and_saves_both_channel_comparisons(self):
        """This test aims to verify that the wave case runs all three models end to end.

        Test ID: AE08
        Given: A small two-channel wave population and one training epoch per model.
        When: Generate its split, train the configured models and create the comparison.
        Expect: The comparison saves one image for displacement and one for velocity.
        Why: Wave experiments must carry both channels through training and plotting.
        """
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = json.loads(CONFIG.read_text())
            case = next(case for case in config["data"]["cases"] if case["name"] == "wave_isotropic")
            case["source"]["n_records"] = 6
            case["source"]["parameters"]["T"] = 4
            config["data"].update({"root": str(root / "data"), "cases": [case], "workers": 1})
            config["data"]["split"]["n_splits"] = 3
            config["data"]["folds"] = [0]
            config["rollout"] = {"history": 2, "frames": 4}
            config["pretraining"] = {"enabled": False, "epochs": 1, "learning_rate": 0.001}
            config["training"].update({"epochs": 1, "batch_size": 1, "scheduler_step": 1})
            config["execution"] = {"accelerator": "cpu", "devices": 1, "strategy": "auto", "workers": 0}
            config["run"].update({"name": "wave-test", "case": "wave_isotropic"})
            config["visualization"]["trajectories_per_role"] = 1
            config["models"] = {
                "lsno": {
                    "shears": [], "core_width": 2,
                    "core_layers": 1, "warp_flows": 1, "warp_width": 2,
                    "warp_modes": 2, "warp_layers": 1, "warp_sigma": 0.5,
                    "warp_steps": 1,
                },
                "sno": {"shears": [], "hidden_channels": 4, "n_layers": 1},
                "fno": {"hidden_channels": 4, "n_modes": [4, 4], "n_layers": 1},
            }
            path = root / "config.json"
            path.write_text(json.dumps(config))
            output = run_comparison(path, 0)
            self.assertTrue((output / "fold-0" / "channel-000.png").is_file())
            self.assertTrue((output / "fold-0" / "channel-001.png").is_file())


if __name__ == "__main__":
    unittest.main()
