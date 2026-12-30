"""Check independent data and transferred-model evaluation."""

from copy import deepcopy
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from datum.config import GeneratedSourceConfig
from datum.preparation import GroupKFoldConfig, prepare_generated
from datum.sources.generated import generate
from datum.storage import load_records
from operatorbench.inference import independent as evaluation
from operatorbench.visualization import evaluation_plots
from operatorbench.models import FNO2d, LSNO, SNO
from operatorbench.training.rollout_training import RolloutTraining
from test_comparison_runner import small_comparison


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.source = {
            "source_id": "diffusion",
            "kind": "generated",
            "provider": "datum",
            "problem": "controlled_diffusion",
            "n_records": 6,
            "generation_seed": 31,
            "parameters": {"N": 8, "T": 4, "dt": 0.01, "stride": 1, "ic_max_mode": 2},
        }

    def test_evaluation_source_uses_history_plus_forecast(self):
        """This test aims to verify that evaluation generates history plus forecast frames.

        Test ID: EV01
        Given: A trained source with two history frames and a request for four predictions.
        When: Build the source configuration for a 16x16 evaluation grid.
        Expect: The source requests six frames at size 16 and keeps the original time spacing.
        Why: A forecast step needs a target after the complete input history.
        """
        source = evaluation._evaluation_source(
            self.source,
            grid_size=16,
            steps=4,
            history=2,
            seed=97,
            count=3,
            max_step=None,
            max_steps=None,
            solver_dt=None,
        )
        self.assertEqual(source["parameters"]["T"], 6)
        self.assertEqual(source["parameters"]["N"], 16)
        self.assertEqual(source["parameters"]["dt"], 0.01)
        self.assertEqual(source["parameters"]["stride"], 1)
        self.assertEqual(source["generation_seed"], 97)
        self.assertEqual(source["n_records"], 3)

    def test_solver_grid_inheritance_and_override(self):
        """Independent evaluation preserves or overrides the internal resolution.

        Test ID: EV16
        Given: Generated training recipes using current or historical solver-grid keys.
        When: Evaluate on a different saved grid, with and without a solver override.
        Expect: The two resolutions are independent and the training source stays intact.
        Why: A resolution-transfer evaluation must generate its intended numerical targets.
        """
        args = dict(grid_size=16, steps=2, history=1, seed=97, count=1,
                    max_step=None, max_steps=None, solver_dt=None)
        for problem, key in (("controlled_diffusion", "solver_N"),
                             ("kelvin_helmholtz", "n_dns"),
                             ("forced_navier_stokes", "solve_N")):
            with self.subTest(problem=problem):
                source = deepcopy(self.source)
                source.update(problem=problem, parameters={"N": 8, key: 32, "T": 4})
                before = deepcopy(source)
                inherited = evaluation._evaluation_source(source, **args)
                self.assertEqual(inherited["parameters"][key], 32)
                override = evaluation._evaluation_source(source, solver_grid_size=64, **args)
                self.assertEqual(override["parameters"], {"N": 16, "T": 3, "solver_N": 64})
                self.assertEqual(source, before)

    def test_fixed_diffusivity_pairs_initial_conditions(self):
        """Evaluate an isotropic source at two physical diffusivities.

        Test ID: EV17
        Given: A scalar or mixed training recipe and one independent seed.
        When: Generate a fixed-coefficient population at two diffusivities.
        Expect: Identical initial fields and group IDs, distinct futures and record IDs.
        Why: Paired comparisons must isolate the effect of the PDE coefficient.
        """
        args = dict(grid_size=8, history=2, steps=2, seed=97, count=2,
                    max_step=None, max_steps=None, solver_dt=None)
        for recipe in ({"diffusion_trace": 0.02}, {"diffusivities": [0.005, 0.02]}):
            source = deepcopy(self.source)
            source["parameters"].update(recipe)
            before = deepcopy(source)
            populations = []
            for kappa in (0.005, 0.04):
                options = evaluation._evaluation_source(source, diffusivity=kappa, **args)
                options.pop("kind")
                self.assertEqual(options["parameters"]["diffusion_trace"], 2 * kappa)
                self.assertNotIn("diffusivities", options["parameters"])
                populations.append(generate(GeneratedSourceConfig(**options)))
            for slow, fast in zip(*populations, strict=True):
                self.assertEqual(slow.group_id, fast.group_id)
                self.assertNotEqual(slow.record_id, fast.record_id)
                slow_values = slow.fields["state"].values
                fast_values = fast.fields["state"].values
                np.testing.assert_array_equal(slow_values[0], fast_values[0])
                self.assertLess(np.linalg.norm(fast_values[-1]), np.linalg.norm(slow_values[-1]))
            self.assertEqual(source, before)

    def test_fixed_diffusivity_checks_problem_and_value(self):
        """Restrict the scalar evaluation override to its physical domain.

        Test ID: EV18
        Given: An invalid scalar, anisotropic diffusion, or a different PDE.
        When: Request a fixed physical diffusivity for evaluation.
        Expect: The request fails before test-data generation.
        Why: A scalar diffusivity denotes a positive isotropic tensor.
        """
        args = dict(grid_size=8, history=2, steps=2, seed=97, count=2,
                    max_step=None, max_steps=None, solver_dt=None)
        for invalid in (0, -1, float("inf"), float("nan"), 1e308, True, "0.01"):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "diffusivity"):
                evaluation._evaluation_source(self.source, diffusivity=invalid, **args)
        for problem, ratio in (("controlled_wave", 1), ("controlled_diffusion", 3)):
            source = deepcopy(self.source)
            source["problem"] = problem
            source["parameters"]["anisotropy_ratio"] = ratio
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, "isotropic"):
                evaluation._evaluation_source(source, diffusivity=0.01, **args)

    def test_wave_advection_and_tensor_sweeps_pair_initial_fields(self):
        """EV19. Every target gets fixed scalar physics and the same independent Cauchy data."""
        wave = {"sampler": "pulse_packet_mixture", "ic_max_mode": 6}
        cases = (
            ("controlled_wave", wave, "wave_speeds", "wave_speed", (0.5, 1.5),
             ({"wave_speed_squared_trace": 0.5}, {"wave_speed_squared_trace": 4.5})),
            ("controlled_wave", {**wave, "anisotropy_ratio": 8, "wave_speed_squared_trace": 2},
             "principal_angles_degrees", "principal_angle_degrees", (-15, 45),
             ({"angle_degrees": -15.0}, {"angle_degrees": 45.0})),
            ("controlled_diffusion", {"anisotropy_ratio": 8, "diffusion_trace": 0.02},
             "principal_angles_degrees", "principal_angle_degrees", (-15, 45),
             ({"angle_degrees": -15.0}, {"angle_degrees": 45.0})),
            ("linear_advection", {"sampler": "fourier", "cx": -2.0, "cy": 0.75},
             "speed_multipliers", "speed_multiplier", (0.5, 1.5),
             ({"cx": -1.0, "cy": 0.375}, {"cx": -3.0, "cy": 1.125})),
        )
        for problem, recipe, population, override, points, expected in cases:
            with self.subTest(problem=problem, override=override):
                source = deepcopy(self.source)
                source["problem"] = problem
                source["parameters"].update(recipe, N=32, dt=0.05)
                source["parameters"][population] = [1, 2]
                before = deepcopy(source)
                runs = []
                for point, scalar in zip(points, expected, strict=True):
                    options = evaluation._evaluation_source(
                        source, grid_size=32, history=2, steps=2, seed=97, count=2,
                        max_step=None, max_steps=None, solver_dt=None, **{override: point},
                    )
                    options.pop("kind")
                    expected_params = dict(source["parameters"], **scalar)
                    del expected_params[population]
                    self.assertEqual(options["parameters"], expected_params)
                    runs.append(generate(GeneratedSourceConfig(**options)))
                self.assertEqual(source, before)
                for first, second in zip(*runs, strict=True):
                    self.assertEqual(first.group_id, second.group_id)
                    self.assertNotEqual(first.record_id, second.record_id)
                    a, b = (record.fields["state"].values for record in (first, second))
                    np.testing.assert_array_equal(a[0], b[0])
                    self.assertFalse(np.array_equal(a[-1], b[-1]))

    def test_physical_overrides_reject_incompatible_problems_and_invalid_values(self):
        """EV20. Reject concurrent, inapplicable or unrepresentable coefficient overrides."""
        cases = (
            ("controlled_wave", {}, {"wave_speed": 1.0, "principal_angle_degrees": 5}),
            ("controlled_wave", {}, {"principal_angle_degrees": 15}),
            ("controlled_wave", {"anisotropy_ratio": 8}, {"wave_speed": 1}),
            ("controlled_wave", {}, {"wave_speed": 1e-300}),
            ("controlled_wave", {}, {"wave_speed": 1e300}),
            ("controlled_wave", {"anisotropy_ratio": 8}, {"principal_angle_degrees": float("nan")}),
            ("controlled_diffusion", {}, {"wave_speed": 1}),
            ("linear_advection", {"sampler": "bent_ridge"}, {"speed_multiplier": 2}),
            ("linear_advection", {"cx": 0, "cy": 0}, {"speed_multiplier": 1}),
            ("linear_advection", {"cx": 1e308}, {"speed_multiplier": 2}),
            ("linear_advection", {}, {"speed_multiplier": True}),
            ("linear_advection", {}, {"speed_multiplier": -1}),
            ("shear_advection", {}, {"speed_multiplier": 2}),
        )
        for problem, parameters, override in cases:
            with self.subTest(problem=problem, override=override), self.assertRaises(ValueError):
                evaluation.fixed_parameters({"problem": problem, "parameters": parameters}, **override)
        defaults = evaluation.fixed_parameters(
            {"problem": "linear_advection", "parameters": {}}, speed_multiplier=0.5,
        )
        self.assertEqual(defaults, {"cx": 0.5, "cy": 0.35})

    def test_evaluation_source_does_not_mutate_training_source(self):
        """This test aims to verify that evaluation leaves the training source unchanged.

        Test ID: EV02
        Given: A saved 8x8, four-frame training source.
        When: Build an evaluation source with a new size and horizon.
        Expect: The original source and its parameters remain unchanged.
        Why: Evaluation must not alter the provenance of the trained models.
        """
        original = deepcopy(self.source)
        evaluation._evaluation_source(
            self.source,
            grid_size=16,
            steps=4,
            history=2,
            seed=97,
            count=3,
            max_step=None,
            max_steps=None,
            solver_dt=None,
        )
        self.assertEqual(self.source, original)

    def test_original_seed_is_rejected(self):
        """This test aims to verify that evaluation rejects the training population's seed.

        Test ID: EV03
        Given: A training population generated with seed 31.
        When: Request independent evaluation with that same seed.
        Expect: A ValueError identifies the seed conflict.
        Why: A separate grid or horizon does not make the sampled initial conditions independent.
        """
        with self.assertRaisesRegex(ValueError, "seed must differ"):
            evaluation._evaluation_source(
                self.source,
                grid_size=16,
                steps=4,
                history=2,
                seed=31,
                count=3,
                max_step=None,
                max_steps=None,
                solver_dt=None,
            )

    def test_one_hundred_steps_generate_history_and_targets(self):
        """This test aims to verify that a 100-step forecast includes the input history.

        Test ID: EV07
        Given: A training history of 10 frames.
        When: Request 100 forecast steps at 128x128.
        Expect: Datum is configured to save 110 frames at 128x128.
        Why: Forecast length counts targets, not the observed history.
        """
        source = evaluation._evaluation_source(
            self.source,
            grid_size=128,
            steps=100,
            history=10,
            seed=97,
            count=3,
            max_step=None,
            max_steps=None,
            solver_dt=None,
        )
        self.assertEqual(source["parameters"]["T"], 110)
        self.assertEqual(source["parameters"]["N"], 128)

    def test_normalized_checkpoint_requires_scale(self):
        """This test aims to verify that normalized checkpoints require their saved scale.

        Test ID: EV08
        Given: A run configured for max-absolute normalization and a checkpoint without a scale.
        When: Load the checkpoint for evaluation.
        Expect: A ValueError identifies the missing scale.
        Why: Predictions cannot be evaluated in physical units without training normalization.
        """
        parameters = {
            "in_channels": 2,
            "out_channels": 1,
            "hidden_channels": 4,
            "n_modes": (4, 4),
            "n_layers": 1,
        }
        model = FNO2d(**parameters)
        module = RolloutTraining(model, loss="mse")
        settings = {
            "model": {"model": "fno", "parameters": parameters},
            "training": {"normalization": "max_abs"},
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.ckpt"
            torch.save({"state_dict": module.state_dict()}, path)
            with self.assertRaisesRegex(ValueError, "no scale"):
                evaluation._load_model(settings, path, 16, "cpu")

    def test_matching_scientific_group_is_rejected(self):
        """This test aims to verify that evaluation rejects overlap with the original population.

        Test ID: EV04
        Given: An original manifest and a generated test record with the same group ID.
        When: Check evaluation data independence.
        Expect: A ValueError names the overlapping group.
        Why: Training, validation and old test relatives must not enter independent evaluation.
        """
        with tempfile.TemporaryDirectory() as temporary:
            problem = Path(temporary)
            (problem / "data").mkdir()
            (problem / "data" / "manifest.json").write_text(
                json.dumps({"records": [{"group_id": "shared"}]})
            )
            with self.assertRaisesRegex(ValueError, "shared"):
                evaluation._check_independent(
                    problem, [SimpleNamespace(group_id="shared")]
                )

    def test_comparison_ignores_old_data_paths(self):
        """This test aims to verify that moved data paths do not block model comparison.

        Test ID: EV09
        Given: Two saved models with the same source and history but different old data paths.
        When: Resolve their shared evaluation settings.
        Expect: The models are accepted as sharing the same source.
        Why: A saved directory path does not define the scientific test population.
        """
        case = {
            "name": "diffusion",
            "task": {"fields": ["state"], "history": 2, "frames": 4},
            "source": self.source,
            "artifact_path": "/old/location",
            "split": {"policy": "group_kfold", "n_splits": 3, "seed": 43},
            "folds": [0],
        }
        other = {**case, "artifact_path": "/another/location"}
        first = {
            "run": {"case": "diffusion", "fold": 0},
            "data": {"cases": [case]},
        }
        second = {
            "run": {"case": "diffusion", "fold": 0},
            "data": {"cases": [other]},
        }
        resolved, history = evaluation._shared_settings(
            [(first, Path("one"), None), (second, Path("two"), None)]
        )
        self.assertEqual(resolved["source"], self.source)
        self.assertEqual(history, 2)

    def test_comparison_rejects_different_source_settings(self):
        """This test aims to verify that model comparison rejects different training sources.

        Test ID: EV10
        Given: Two saved models whose source configurations use different seeds.
        When: Resolve their shared evaluation settings.
        Expect: A ValueError identifies the incompatible run.
        Why: One evaluation must have an unambiguous original population and PDE.
        """
        case = {
            "name": "diffusion",
            "source": self.source,
            "artifact_path": "/generated",
            "task": {"fields": ["state"], "history": 2, "frames": 4},
            "split": {"policy": "group_kfold", "n_splits": 3, "seed": 43},
            "folds": [0],
        }
        changed = deepcopy(case)
        changed["source"]["generation_seed"] = 32
        first = {
            "run": {"case": "diffusion", "fold": 0},
            "data": {"cases": [case]},
        }
        second = {
            "run": {"case": "diffusion", "fold": 0},
            "data": {"cases": [changed]},
        }
        with self.assertRaisesRegex(ValueError, "different data or history"):
            evaluation._shared_settings(
                [(first, Path("one"), None), (second, Path("two"), None)]
            )

    def test_numerical_solver_cap_can_be_reduced(self):
        """This test aims to verify that evaluation can override a numerical solver cap.

        Test ID: EV05
        Given: A source with max_step 0.001.
        When: Build a higher-resolution source with max_step 0.0005.
        Expect: The numerical cap changes without changing the observation interval.
        Why: Refining the grid can require smaller integration steps.
        """
        self.source["problem"] = "navier_stokes"
        self.source["parameters"]["max_step"] = 0.001
        source = evaluation._evaluation_source(
            self.source,
            grid_size=16,
            steps=4,
            history=2,
            seed=97,
            count=3,
            max_step=0.0005,
            max_steps=None,
            solver_dt=None,
        )
        self.assertEqual(source["parameters"]["max_step"], 0.0005)
        self.assertEqual(source["parameters"]["dt"], 0.01)

    def test_multi_model_fine_grid_and_longer_rollout(self):
        """This test aims to verify that saved models evaluate a longer fine-grid forecast.

        Test ID: EV06
        Given: FNO, SNO and LSNO checkpoints for 8x8, four-frame diffusion trajectories.
        When: Evaluate them at 16x16 for four forecasts using two independently seeded trajectories.
        Expect: Data, each model's four predictions, metrics, provenance and field plots are saved.
        Why: Resolution transfer and longer rollouts must work together without training-data leakage.
        """
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = small_comparison(root)
            problem = root / "campaign" / "diffusion"
            problem.parent.mkdir(parents=True)
            case = config["data"]["cases"][0]
            prepare_generated(
                GeneratedSourceConfig(
                    **{
                        key: value
                        for key, value in case["source"].items()
                        if key != "kind"
                    }
                ),
                problem,
                split=GroupKFoldConfig(n_splits=3, seed=43),
                workers=1,
            )
            for name, constructor in (("fno", FNO2d), ("sno", SNO), ("lsno", LSNO)):
                parameters = deepcopy(config["models"][name])
                if name == "fno":
                    parameters.update(in_channels=2, out_channels=1)
                else:
                    parameters.update(history=2, channels_per_frame=1, grid_size=8)
                model = constructor(**parameters)
                module = RolloutTraining(
                    model, loss="mse", normalization_scale=torch.tensor([2.0])
                )
                directory = problem / "runs" / name
                (directory / "checkpoints").mkdir(parents=True)
                settings = {
                    "run": {"case": "diffusion", "fold": 0},
                    "data": {"cases": [case]},
                    "model": {"model": name, "parameters": parameters},
                    "training": {"normalization": "max_abs"},
                }
                (directory / "config.json").write_text(json.dumps(settings))
                torch.save(
                    {"state_dict": module.state_dict()},
                    directory / "checkpoints" / "best-epoch=000.ckpt",
                )
            output = root / "evaluation"
            evaluation.evaluate(
                problem,
                0,
                grid_size=16,
                steps=4,
                seed=97,
                count=2,
                output=output,
                workers=1,
                device="cpu",
                plot_count=1,
                gif_stride=2,
            )
            metadata = json.loads((output / "evaluation.json").read_text())
            self.assertEqual(metadata["forecast_steps"], 4)
            self.assertEqual(metadata["history"], 2)
            self.assertEqual(metadata["source"]["parameters"]["T"], 6)
            self.assertEqual(set(metadata["models"]), {"FNO", "SNO", "LSNO"})
            records = load_records(output / "data")
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0].fields["state"].values.shape, (6, 1, 16, 16))
            original = json.loads((problem / "data" / "manifest.json").read_text())
            self.assertFalse(
                {r.group_id for r in records}
                & {r["group_id"] for r in original["records"]}
            )
            for model in metadata["models"].values():
                self.assertEqual(model["normalization_scale"], [2.0])
                prediction = np.load(
                    output / model["predictions"] / "trajectory-0000.npy"
                )
                self.assertEqual(prediction.shape, (4, 16, 16, 1))
                self.assertTrue(np.isfinite(prediction).all())
            self.assertTrue((output / "plots" / "metrics.png").is_file())
            self.assertTrue(
                (output / "plots" / "trajectory-0000-channel-000.png").is_file()
            )
            self.assertTrue((output / "per_step.csv").is_file())
            with (output / "per_trajectory.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), len(records) * len(metadata["models"]))
            record_indices = {record.record_id: i for i, record in enumerate(records)}
            for row in rows:
                index = record_indices[row["record_id"]]
                self.assertEqual(row["group_id"], records[index].group_id)
                reference = records[index].fields["state"].values[2:].transpose(0, 2, 3, 1)
                prediction_dir = output / metadata["models"][row["model"]]["predictions"]
                prediction = np.load(prediction_dir / f"trajectory-{index:04d}.npy")
                reference = reference.astype(np.float64)
                expected = np.linalg.norm(prediction - reference) / np.linalg.norm(reference)
                self.assertAlmostEqual(float(row["full_relative_l2"]), expected)
            self.assertEqual(
                set(json.loads((output / "metrics.json").read_text())),
                {"FNO", "SNO", "LSNO"},
            )
            self.assertEqual(metadata["gif_stride"], 2)
            for name in ("comparison", "fno-1", "sno-1", "lsno-1"):
                path = (
                    output / "plots" / "gifs" / name / "trajectory-0000-channel-000.gif"
                )
                with Image.open(path) as gif:
                    self.assertEqual(gif.n_frames, 3)

    def test_gif_stride_preserves_actual_steps_and_time(self):
        """This test aims to verify that GIF frames retain their actual forecast time.

        Test ID: EV11
        Given: Six forecasts, history two and observation times 0.2 through 0.7.
        When: Animate with a stride of two.
        Expect: Forecasts 1, 3, 5 and 6 appear with their original time and frame labels.
        Why: Skipping animation frames must not misrepresent the simulation timeline.
        """
        reference = np.arange(6, dtype=float)[:, None, None] * np.ones((6, 2, 2))
        times = np.arange(2, 8) / 10
        shown = []

        class Writer:
            def __init__(self, fps):
                pass

            @contextmanager
            def saving(self, figure, path, dpi):
                self.figure = figure
                yield self

            def grab_frame(self):
                axis = self.figure.axes[0]
                shown.append(
                    (
                        float(axis.images[0].get_array()[0, 0]),
                        axis.get_title(),
                        self.figure._suptitle.get_text(),
                    )
                )

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(evaluation_plots, "PillowWriter", Writer),
        ):
            evaluation_plots.save_evaluation_gif(
                reference,
                {"FNO": reference + 1},
                times,
                Path(temporary) / "out.gif",
                history=2,
                stride=2,
            )
        self.assertEqual([entry[0] for entry in shown], [0, 2, 4, 5])
        self.assertEqual(
            [entry[1] for entry in shown],
            [
                "Field · step 1\nframe 2",
                "Field · step 3\nframe 4",
                "Field · step 5\nframe 6",
                "Field · step 6\nframe 7",
            ],
        )
        self.assertEqual(
            [entry[2] for entry in shown],
            ["Time 0.2", "Time 0.4", "Time 0.6", "Time 0.7"],
        )

    def test_comparison_gif_shows_every_model_and_error(self):
        """This test aims to verify that a comparison GIF animates every model's error.

        Test ID: EV13
        Given: A numerical trajectory and two models with distinct predictions.
        When: Render their comparison GIF.
        Expect: Each frame shows the reference and both models with their signed errors.
        Why: A shared animation must compare every model against the same trajectory.
        """
        reference = np.array([np.ones((2, 2)), np.full((2, 2), 2.0)])
        predictions = {"FNO": reference + 1, "LSNO": reference - 2}
        shown = []

        class Writer:
            def __init__(self, fps):
                pass

            @contextmanager
            def saving(self, figure, path, dpi):
                self.figure = figure
                yield self

            def grab_frame(self):
                axes = self.figure.axes
                shown.append(
                    [
                        float(axes[index].images[0].get_array()[0, 0])
                        for index in (0, 2, 3, 4, 5)
                    ]
                )

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(evaluation_plots, "PillowWriter", Writer),
        ):
            evaluation_plots.save_evaluation_gif(
                reference,
                predictions,
                [0.1, 0.2],
                Path(temporary) / "out.gif",
                history=1,
                stride=1,
            )
        self.assertEqual(shown, [[1, 2, 1, -1, -2], [2, 3, 1, 0, -2]])

    def test_gif_field_color_limits_follow_numerical_trajectory(self):
        """This test aims to verify that GIF field colors use numerical limits.

        Test ID: EV14
        Given: Numerical values from -3 to 4 and predictions from -100 to 100.
        When: Render a GIF that skips the frame containing the numerical minimum.
        Expect: Every numerical and prediction field uses fixed limits -3 and 4.
        Why: Prediction outliers must not wash out comparable numerical fields.
        """
        reference = np.array([[[0.0, 1.0]], [[-3.0, 0.0]], [[0.0, 4.0]]])
        predictions = {
            "FNO": np.full_like(reference, 100),
            "LSNO": np.full_like(reference, -100),
        }
        limits = []

        class Writer:
            def __init__(self, fps):
                pass

            @contextmanager
            def saving(self, figure, path, dpi):
                self.figure = figure
                yield self

            def grab_frame(self):
                limits.append(
                    [self.figure.axes[i].images[0].get_clim() for i in (0, 2, 4)]
                )

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(evaluation_plots, "PillowWriter", Writer),
        ):
            evaluation_plots.save_evaluation_gif(
                reference,
                predictions,
                [0.1, 0.2, 0.3],
                Path(temporary) / "out.gif",
                history=1,
                stride=2,
            )
        self.assertEqual(limits, [[(-3, 4)] * 3] * 2)

    def test_gif_stride_must_be_positive(self):
        """This test aims to verify that evaluation rejects a nonpositive GIF stride.

        Test ID: EV12
        Given: A GIF stride of zero.
        When: Start evaluation.
        Expect: A ValueError identifies gif_stride before data generation.
        Why: Animation sampling needs a positive interval.
        """
        with self.assertRaisesRegex(ValueError, "gif_stride"):
            evaluation.evaluate(
                "problem",
                0,
                grid_size=16,
                steps=4,
                seed=97,
                count=2,
                output="output",
                gif_stride=0,
            )

    def test_independent_evaluation_rejects_well_before_generation(self):
        """This test aims to verify that independent evaluation rejects external Well populations.

        Test ID: EV15
        Given: A saved Well run using its official membership and an unread local raw path.
        When: Request a generated evaluation population.
        Expect: Evaluation reports the official-test requirement without generating data or output.
        Why: Independent simulation controls cannot resample a fixed external benchmark.
        """
        case = {
            "name": "well",
            "artifact_path": "/artifacts/well",
            "source": {
                "kind": "external",
                "provider": "the_well",
                "source_id": "well",
                "dataset_id": "release-a",
                "dataset_name": "helmholtz_staircase",
                "data_path": "/raw/well",
            },
            "split": {"policy": "official"},
            "folds": [0],
            "task": {"fields": ["pressure"], "history": 2, "frames": 4},
        }
        settings = {"run": {"case": "well", "fold": 0}, "data": {"cases": [case]}}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "evaluation"
            with (
                patch.object(
                    evaluation,
                    "saved_runs",
                    return_value=[(settings, Path("run"), None)],
                ),
                patch.object(
                    evaluation,
                    "generate",
                    side_effect=AssertionError("must not generate"),
                ),
                self.assertRaisesRegex(ValueError, "official test membership"),
            ):
                evaluation.evaluate(
                    "problem", 0, grid_size=8, steps=2, seed=97, count=2, output=output
                )
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
