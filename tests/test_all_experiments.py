"""Check the complete generated-data experiment configuration."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from datum.config import GeneratedSourceConfig
from datum.preparation import load_prepared
from datum.records import RecordRef
from datum.sources.generated import generate
from datum.splits import make_split_plan
from operatorbench.data.case_data import load_source_case
from operatorbench.data.data_config import parse_case_config
from operatorbench.data.batches import TrajectoryLayout
from operatorbench.data.trajectories import Channel
from operatorbench.experiments.experiment_config import load_comparison
from operatorbench.experiments.comparisons import (
    _comparison_model_settings,
    _same_comparison_plan,
    run_all_comparisons,
    run_comparison,
)
from operatorbench.experiments.run_models import (
    _joint_module,
    _model,
    _pretraining_module,
)

CONFIG = Path(__file__).resolve().parents[1] / "examples" / "all_experiments.json"


def model_case(values):
    """Describe only the data dimensions consumed by model configuration."""
    channels = tuple(
        Channel("state", f"component-{i}", None) for i in range(values.shape[-1])
    )
    return SimpleNamespace(
        name="case",
        path=Path("/tmp/case"),
        fold=0,
        history=10,
        layout=TrajectoryLayout(tuple(values.shape[1:]), channels, (None, None, None)),
    )


def forced_flow_case():
    """Declare a forced-flow source with explicit solve and observation grids."""
    return {
        "name": "forced_navier_stokes",
        "artifact_path": "/tmp/forced-flow-template",
        "source": {
            "kind": "generated",
            "provider": "datum",
            "source_id": "forced-flow",
            "problem": "forced_navier_stokes",
            "n_records": 1280,
            "generation_seed": 31,
            "parameters": {
                "N": 64,
                "solve_N": 256,
                "T": 50,
                "dt": 1.0,
                "solver_dt": 0.0001,
                "nu": 0.001,
                "max_steps": 500000,
            },
        },
        "task": {"fields": ["state"], "history": 10, "frames": 50},
        "split": {"policy": "group_kfold", "n_splits": 5, "seed": 43},
        "folds": [0, 1, 2, 3, 4],
    }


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

    def test_campaign_has_one_model_section_and_per_case_folds(self):
        """This test aims to verify that the campaign declares models and folds once.

        Test ID: AE24
        Given: The all-experiments JSON configuration.
        When: Inspect its top-level sections and data settings.
        Expect: Models are in models, each case declares its folds, and model and comparison are absent.
        Why: The configuration should have one clear place for each choice.
        """
        raw = json.loads(CONFIG.read_text())
        self.assertEqual(list(raw["models"]), ["lsno", "sno", "fno"])
        for case in raw["data"]["cases"]:
            self.assertEqual(case["folds"], [0, 1, 2, 3, 4])
        self.assertNotIn("model", raw)
        self.assertNotIn("comparison", raw)

    def test_resume_rejects_removed_plan_schema(self):
        """This test aims to verify that resume rejects an obsolete configuration schema.

        Test ID: AE25
        Given: A saved plan with the earlier base-model section and equivalent resolved models.
        When: Compare it with the current canonical campaign plan.
        Expect: The plans do not match the canonical saved configuration.
        Why: Resume must reproduce the exact saved canonical configuration without legacy fallbacks.
        """
        current = deepcopy(self.plan)
        saved = deepcopy(current)
        saved["experiment"]["model"] = {
            "model": "lsno",
            "parameters": {"history": 10, "grid_size": 128},
        }
        saved["comparison"]["model_parameters"]["lsno"]["grid_size"] = None
        self.assertFalse(_same_comparison_plan(saved, current))

    def test_resume_rejects_a_changed_model_architecture(self):
        """This test aims to verify that resume rejects a changed model architecture.

        Test ID: AE26
        Given: A saved plan with a different LSNO core width.
        When: Compare it with the current canonical campaign plan.
        Expect: The plans do not match.
        Why: A checkpoint must not be resumed with a different architecture.
        """
        current = deepcopy(self.plan)
        saved = deepcopy(current)
        saved["comparison"]["model_parameters"]["lsno"]["core_width"] = 11
        self.assertFalse(_same_comparison_plan(saved, current))

    def test_loss_setting_reaches_joint_training(self):
        """This test aims to verify that the runner passes the selected loss to joint training.

        Test ID: AE20
        Given: Experiment settings selecting either mse or relative_l2.
        When: Construct the joint-training module for each selection.
        Expect: The constructor receives the selected loss.
        Why: Changing the configuration must change the objective used in joint training.
        """
        for loss in ("mse", "relative_l2"):
            with (
                self.subTest(loss=loss),
                patch(
                    "operatorbench.experiments.run_models.RolloutTraining"
                ) as constructor,
            ):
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
            with (
                self.subTest(loss=loss),
                patch(
                    "operatorbench.experiments.run_models.TransportPretraining"
                ) as constructor,
            ):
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

    def test_campaign_schedules_all_fifteen_cases(self):
        """This test aims to verify that the complete campaign schedules every problem.

        Test ID: AE15
        Given: The all-experiments configuration with CPU execution for the scheduling check.
        When: Start the campaign without a case index.
        Expect: Each of the fifteen case indices is passed to the comparison runner.
        Why: No problem should be omitted from the configured campaign.
        """
        with tempfile.TemporaryDirectory() as directory:
            config = json.loads(CONFIG.read_text())
            for case in config["data"]["cases"]:
                case["artifact_path"] = str(Path(directory) / "runs" / case["name"])
            config["execution"].update(
                {"accelerator": "cpu", "devices": 1, "strategy": "auto"}
            )
            path = Path(directory) / "experiment.json"
            path.write_text(json.dumps(config))
            with patch(
                "operatorbench.experiments.comparisons.run_comparison",
                return_value=Path("output"),
            ) as run:
                run_all_comparisons(path)
        self.assertEqual([call.args[1] for call in run.call_args_list], list(range(15)))

    def test_all_generated_problem_variants_are_present(self):
        """This test aims to verify that the configuration includes every planned generated variant.

        Test ID: AE01
        Given: The requested diffusion, wave, advection, Burgers, Navier-Stokes and Euler variants.
        When: Read the complete configuration.
        Expect: All fifteen named cases appear once with distinct preparation paths.
        Why: Each requested problem must be addressable as a separate array job.
        """
        expected = {
            "turbulence",
            "navier_stokes",
            "euler_vortex_patches",
            "burgers_inviscid",
            "burgers_viscous",
            "polygonal_shocks",
            "spiral_shocks",
            "sheared_stripes",
            "diffusion_isotropic",
            "diffusion_anisotropic",
            "wave_isotropic",
            "wave_anisotropic",
            "advection_fourier",
            "advection_bent_ridge",
            "advection_anisotropic_ridge",
        }
        self.assertEqual({case["name"] for case in self.cases}, expected)
        self.assertEqual(
            len({case["artifact_path"] for case in self.cases}), len(expected)
        )

    def test_each_case_uses_requested_trajectory_count_and_observations(self):
        """The trajectory budget includes complete parameter groups and 50 frames.

        Test ID: AE02
        Given: The complete generated-data configuration.
        When: Read the source settings of each case.
        Expect: Cases 9–12 request 1,278 trajectories; other cases request 1,280.
        Why: All comparisons must use the requested sample count and frame count.
        """
        for index, case in enumerate(self.cases):
            with self.subTest(case=case["name"]):
                source = case["source"]
                self.assertEqual(source["n_records"], 1278 if 9 <= index <= 12 else 1280)
                self.assertEqual(source["parameters"]["T"], 50)

    def test_mixed_diffusion_prepares_balanced_disjoint_initial_fields(self):
        """This test aims to verify the mixed case through the runner's fold loader.

        Test ID: AE27
        Given: Five initial fields and the campaign's five isotropic diffusivities.
        When: Prepare fold zero and replay its saved training, validation and test roles.
        Expect: Each IC occurs in one role with all five coefficients and a single state channel.
        Why: The benchmark must keep unseen fields independent and hide coefficients from the models.
        """
        case = deepcopy(
            next(case for case in self.cases if case["name"] == "diffusion_isotropic")
        )
        kappas = [0.0025, 0.005, 0.01, 0.02, 0.04]
        parameters = case["source"]["parameters"]
        self.assertEqual(parameters["diffusivities"], kappas)
        parameters.update(N=8, T=3, ic_max_mode=2)
        case["source"]["n_records"] = 25
        case["task"].update(history=2, frames=3)
        with tempfile.TemporaryDirectory() as directory:
            case["artifact_path"] = str(Path(directory) / "mixed")
            spec = parse_case_config(case)
            loaded = load_source_case(spec, 0)
            replay = load_source_case(spec, 0, expected=loaded.snapshot)
            self.assertEqual(loaded.snapshot, replay.snapshot)
            records, _ = load_prepared(loaded.path)
        kappas_by_id = {
            record.record_id: record.provenance["parameters"]["diffusion_trace"] / 2
            for record in records
        }
        self.assertEqual(len(loaded.layout.channels), 1)
        self.assertFalse(loaded.layout.static_channels)
        seen_groups = set()
        for role, expected_groups in (("train", 3), ("val", 1), ("test", 1)):
            role_data = getattr(replay, role)
            groups = set(role_data.group_ids)
            self.assertEqual(len(groups), expected_groups)
            self.assertTrue(groups.isdisjoint(seen_groups))
            seen_groups.update(groups)
            pairs = Counter(
                (group, kappas_by_id[record_id])
                for group, record_id in zip(role_data.group_ids, role_data.record_ids)
            )
            self.assertEqual(pairs, {(group, k): 1 for group in groups for k in kappas})

    def test_forced_recipe_retains_its_numerical_declaration(self):
        """This test aims to verify that case parsing retains forced-flow numerical settings.

        Test ID: AE16
        Given: An explicit forced_navier_stokes source declaration.
        When: Parse the canonical case without invoking a solver.
        Expect: It uses a 256-point solve grid, 64-point output, unit observations and 1e-4 integration steps.
        Why: Preparation must retain the intended PDE, solve resolution and integration settings.
        """
        source = parse_case_config(forced_flow_case()).source
        self.assertEqual(source.problem, "forced_navier_stokes")
        params = source.parameters
        self.assertEqual((params["solve_N"], params["N"]), (256, 64))
        self.assertEqual((params["dt"], params["solver_dt"]), (1.0, 0.0001))
        self.assertEqual(params["nu"], 0.001)
        self.assertEqual(params["max_steps"], 500000)

    def test_unimplemented_recipe_is_rejected_by_generation(self):
        """This test aims to verify that generation rejects a declared recipe without a solver.

        Test ID: AE18
        Given: An unknown_recipe declaration reduced to a small numerical request.
        When: Invoke the generated-source dispatcher.
        Expect: A ValueError identifies the unsupported recipe.
        Why: A valid declaration must not silently substitute another PDE implementation.
        """
        source = deepcopy(forced_flow_case()["source"])
        source["problem"] = "unknown_recipe"
        source["n_records"] = 1
        source["parameters"].update(N=8, solve_N=8, T=2, solver_dt=0.1)
        with self.assertRaisesRegex(
            ValueError, "unsupported generated problem.*unknown_recipe"
        ):
            generate(
                GeneratedSourceConfig(
                    **{key: value for key, value in source.items() if key != "kind"}
                )
            )

    def test_source_loader_prepares_forced_flow_with_saved_roles(self):
        """This test aims to verify that source-case preparation supports forced-flow records.

        Test ID: AE17
        Given: A small forced_navier_stokes declaration with a valid generated split.
        When: Load it through the runner's source-case API and replay its saved preparation.
        Expect: Six training, two validation and two test trajectories retain all twelve physical observations.
        Why: The implemented recipe must reach training through public generation and saved membership.
        """
        with tempfile.TemporaryDirectory() as directory:
            case = forced_flow_case()
            case["artifact_path"] = str(Path(directory) / "forced-flow")
            case["source"]["n_records"] = 10
            case["source"]["parameters"].update(
                N=8, solve_N=8, T=12, dt=0.1, solver_dt=0.05, max_steps=100
            )
            case["task"].update(history=10, frames=12)
            case["split"] = {"policy": "group_kfold", "n_splits": 5, "seed": 43}
            specification = parse_case_config(case)
            loaded = load_source_case(specification, 0, workers=1)
            self.assertEqual(
                [loaded.role_count(role) for role in ("train", "val", "test")],
                [6, 2, 2],
            )
            self.assertEqual(loaded.eager.train.trajectories.shape, (6, 12, 8, 8, 1))
            np.testing.assert_allclose(loaded.eager.times, np.arange(1, 13) * 0.1)
            replayed = load_source_case(specification, 0, expected=loaded.snapshot)
            self.assertEqual(replayed.snapshot, loaded.snapshot)
            torch.testing.assert_close(
                replayed.eager.train.trajectories,
                loaded.eager.train.trajectories,
                rtol=0,
                atol=0,
            )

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
                records = generate(
                    GeneratedSourceConfig(
                        **{key: value for key, value in source.items() if key != "kind"}
                    ),
                    workers=1,
                )
                field = records[0].fields[case["task"]["fields"][0]]
                size = source["parameters"]["N"]
                channels = 2 if source["problem"] == "controlled_wave" else 1
                self.assertEqual(field.values.shape, (2, channels, size, size))
                self.assertTrue(np.isfinite(field.values).all())

    def test_generated_observation_times_match_configuration(self):
        """This test aims to verify that every case records observations at the configured interval.

        Test ID: AE09
        Given: The original cases' numerical settings, with one record and two frames.
        When: Generate a trajectory using Datum.
        Expect: Its observation times are zero and the configured dt times stride.
        Why: Forecast steps must correspond to the requested physical time interval.
        """
        for case in self.cases:
            if case["source"]["problem"] == "forced_navier_stokes":
                continue
            with self.subTest(case=case["name"]):
                source = deepcopy(case["source"])
                source["n_records"] = 1
                source["parameters"]["T"] = 2
                records = generate(
                    GeneratedSourceConfig(
                        **{key: value for key, value in source.items() if key != "kind"}
                    ),
                    workers=1,
                )
                field = records[0].fields[case["task"]["fields"][0]]
                np.testing.assert_allclose(
                    field.coordinates["time"],
                    [
                        0.0,
                        source["parameters"]["dt"]
                        * source["parameters"].get("stride", 1),
                    ],
                )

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
            case = model_case(values)
            for name in comparison["models"]:
                with self.subTest(size=size, channels=channels, model=name):
                    model = _comparison_model_settings(
                        settings, comparison, case, name
                    )["model"]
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
            case = model_case(values)
            for name in ("lsno", "sno"):
                with self.subTest(size=size, model=name):
                    params = _comparison_model_settings(
                        settings, comparison, case, name
                    )["model"]["parameters"]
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
            case = model_case(values)
            for name in comparison["models"]:
                with self.subTest(size=size, channels=channels, model=name):
                    resolved = _comparison_model_settings(
                        settings, comparison, case, name
                    )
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
        split = self.cases[0]["split"]
        records = [RecordRef(str(index), str(index)) for index in range(1280)]
        plan = make_split_plan(records, n_splits=split["n_splits"], seed=split["seed"])
        self.assertEqual(len(plan.folds), 5)
        for fold in plan.folds:
            with self.subTest(fold=fold.index):
                self.assertEqual(
                    (len(fold.train), len(fold.val), len(fold.test)), (768, 256, 256)
                )
                train = {record.group_id for record in fold.train}
                val = {record.group_id for record in fold.val}
                test = {record.group_id for record in fold.test}
                self.assertTrue(
                    train.isdisjoint(val)
                    and train.isdisjoint(test)
                    and val.isdisjoint(test)
                )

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
        for case in self.cases:
            self.assertEqual(case["folds"], [0, 1, 2, 3, 4])

    def test_all_case_directories_use_declared_artifact_paths(self):
        """This test aims to verify that every case directory follows its explicit artifact path.

        Test ID: AE13
        Given: The all-experiments configuration with explicit per-case artifact paths.
        When: Load the comparison settings.
        Expect: Each artifact path resolves relative to the configuration file.
        Why: Data, model runs and comparison artifacts should be organized by problem.
        """
        raw = json.loads(CONFIG.read_text())
        for case, original in zip(self.cases, raw["data"]["cases"]):
            with self.subTest(case=case["name"]):
                self.assertEqual(
                    Path(case["artifact_path"]),
                    (CONFIG.parent / original["artifact_path"]).resolve(),
                )

    def test_campaign_uses_the_requested_training_duration(self):
        """This test aims to verify that each model uses the requested training duration.

        Test ID: AE11
        Given: The complete experiment configuration.
        When: Read its training and pretraining settings.
        Expect: Joint training uses 150 epochs and transport pretraining is disabled.
        Why: The campaign must preserve the configured full training protocol.
        """
        experiment = self.plan["experiment"]
        self.assertEqual(experiment["training"]["epochs"], 150)
        self.assertFalse(experiment["pretraining"]["enabled"])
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
            case = next(
                case
                for case in config["data"]["cases"]
                if case["name"] == "wave_isotropic"
            )
            case["source"]["n_records"] = 9  # Three IC groups, each at the three speeds.
            case["source"]["parameters"]["T"] = 4
            config["data"].update({"cases": [case], "workers": 1})
            case["artifact_path"] = str(root / "data" / case["name"])
            case["split"]["n_splits"] = 3
            case["folds"] = [0]
            case["task"].update(history=2, frames=4)
            config["pretraining"] = {
                "enabled": False,
                "epochs": 1,
                "learning_rate": 0.001,
            }
            config["training"].update(
                {"epochs": 1, "batch_size": 1, "scheduler_step": 1}
            )
            config["execution"] = {
                "accelerator": "cpu",
                "devices": 1,
                "strategy": "auto",
                "workers": 0,
            }
            config["run"].update({"name": "wave-test", "case": "wave_isotropic"})
            config["visualization"]["trajectories_per_role"] = 1
            config["models"] = {
                "lsno": {
                    "shears": [],
                    "core_width": 2,
                    "core_layers": 1,
                    "warp_flows": 1,
                    "warp_width": 2,
                    "warp_modes": 2,
                    "warp_layers": 1,
                    "warp_sigma": 0.5,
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
