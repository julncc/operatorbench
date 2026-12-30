"""Check end-to-end model comparisons and saved trajectory identities."""

from operatorbench import runner
from operatorbench.experiments import (
    comparisons,
    execution,
    inspection,
    run_data,
    runtime,
)

from copy import deepcopy
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
import csv
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from operatorbench.inference.prediction import predict_trajectory
from operatorbench.experiments.experiment_config import load_comparison, load_experiment
from operatorbench.visualization import run_plots
from operatorbench.visualization.rollout_plots import save_rollout_gif

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "all_experiments.json"


def small_comparison(root):
    """Configure three small models and disjoint generated trajectory roles."""
    config = json.loads(EXAMPLE.read_text())
    config["data"]["workers"] = 1
    case = next(
        case
        for case in config["data"]["cases"]
        if case["name"] == "diffusion_isotropic"
    )
    case["name"] = "diffusion"
    case["split"]["n_splits"] = 3
    case["folds"] = [0]
    case["artifact_path"] = str(root / "campaign" / "diffusion")
    case["source"]["source_id"] = "diffusion"
    config["data"]["cases"] = [case]
    case["source"]["n_records"] = 6
    parameters = case["source"]["parameters"]
    del parameters["diffusivities"]
    parameters.update(N=8, T=4, dt=0.01, ic_max_mode=2, diffusion_trace=0.02)
    case["task"].update({"history": 2, "frames": 4})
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
    config["pretraining"] = {"enabled": False, "epochs": 1, "learning_rate": 0.001}
    config["training"].update({"epochs": 1, "batch_size": 1, "scheduler_step": 1})
    config["execution"] = {
        "accelerator": "cpu",
        "devices": 1,
        "strategy": "auto",
        "workers": 0,
    }
    config["run"]["name"] = "comparison-test"
    config["visualization"]["trajectories_per_role"] = 1
    return config


def selected_settings(preparation, *, case_name, run_name, fold=0, history=2, frames=4):
    """Declare a complete case for tests that isolate saved-run orchestration."""
    return {
        "data": {
            "workers": 1,
            "cases": [
                {
                    "name": case_name,
                    "artifact_path": str(preparation),
                    "source": {
                        "kind": "generated",
                        "provider": "datum",
                        "source_id": case_name,
                        "problem": "controlled_diffusion",
                        "n_records": 6,
                        "generation_seed": 31,
                        "parameters": {"N": 8, "T": frames, "ic_max_mode": 2},
                    },
                    "split": {"policy": "group_kfold", "n_splits": 3, "seed": 43},
                    "task": {"fields": ["state"], "history": history, "frames": frames},
                    "folds": [0, 1, 2],
                }
            ],
        },
        "run": {
            "case": case_name,
            "name": run_name,
            "fold": fold,
            "seed": 17,
            "test_checkpoint": "last",
        },
    }


class ComparisonRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.path = cls.root / "experiment.json"
        cls.config = small_comparison(cls.root)
        cls.path.write_text(json.dumps(cls.config))
        cls.output = comparisons.run_comparison(
            cls.path,
            0,
            source_revisions={"datum": "datum-test", "operatorbench": "operator-test"},
        )
        cls.preparation = cls.root / "campaign" / "diffusion"

    def run_path(self, model):
        return self.preparation / "runs" / f"comparison-test-{model}-fold-0"

    def test_all_cases_create_separate_comparison_images(self):
        """This test aims to verify that an all-case run creates comparisons for both problems.

        Test ID: CR15
        Given: Two small generated cases, one fold and one FNO model.
        When: Generate the data, train the models and compare both cases.
        Expect: Each case has its own saved test comparison image.
        Why: The all-case entry point must connect case selection to real training and plotting.
        """
        config = small_comparison(self.root / "all-cases")
        config["run"].pop("case", None)
        second = deepcopy(config["data"]["cases"][0])
        second["name"] = "second"
        second["artifact_path"] = str(Path(second["artifact_path"]).parent / "second")
        second["source"]["source_id"] = "second-source"
        config["data"]["cases"].append(second)
        config["models"] = {"fno": config["models"]["fno"]}
        path = self.root / "all-cases.json"
        path.write_text(json.dumps(config))
        outputs = comparisons.run_all_comparisons(path)
        self.assertEqual(len(outputs), 2)
        for output in outputs:
            with self.subTest(output=output):
                self.assertTrue((output / "fold-0" / "channel-000.png").is_file())

    def test_each_model_saves_train_and_validation_images(self):
        """This test aims to verify that every trained model saves its requested inspection images.

        Test ID: CR01
        Given: One requested train and validation trajectory for LSNO, SNO and FNO.
        When: Finish the configured one-fold comparison.
        Expect: Each model run has a PNG for both roles and the selected scalar channel.
        Why: Readers need to see each model's predictions on training and validation data.
        """
        for model in ("lsno", "sno", "fno"):
            for role in ("train", "val"):
                with self.subTest(model=model, role=role):
                    path = (
                        self.run_path(model)
                        / "plots"
                        / "predictions"
                        / role
                        / "trajectory-000-channel-000.png"
                    )
                    self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_each_model_saves_a_loss_plot(self):
        """This test aims to verify that each completed model saves its loss curves.

        Test ID: CR17
        Given: Three models with training and validation epoch metrics.
        When: Finish the comparison.
        Expect: Each run contains a PNG at plots/loss.png.
        Why: The learning curves must be available for each trained model.
        """
        for model in ("lsno", "sno", "fno"):
            with self.subTest(model=model):
                self.assertTrue(
                    (self.run_path(model) / "plots/loss.png")
                    .read_bytes()
                    .startswith(b"\x89PNG\r\n\x1a\n")
                )

    def test_each_model_saves_train_and_validation_gifs(self):
        """This test aims to verify that each model saves animated forecasts.

        Test ID: CR25
        Given: Each model forecasts two frames for one train and validation record.
        When: Finish the comparison.
        Expect: Each selected record has a two-frame GIF.
        Why: Both the training and validation predictions must be inspectable over time.
        """
        for model in ("lsno", "sno", "fno"):
            for role in ("train", "val"):
                path = (
                    self.run_path(model)
                    / "plots"
                    / "predictions"
                    / role
                    / "trajectory-000-channel-000.gif"
                )
                with (
                    self.subTest(model=model, role=role),
                    Image.open(path) as animation,
                ):
                    self.assertEqual(animation.n_frames, 2)

    def test_saved_comparison_discovers_completed_models(self):
        """This test aims to verify that saved comparisons include each completed model.

        Test ID: CR26
        Given: Completed LSNO, SNO and FNO runs for the same problem and fold.
        When: Compare saved models on CPU.
        Expect: One comparison contains all three best checkpoints and a test image.
        Why: Already trained models must be comparable without repeating training.
        """
        with patch.object(
            runtime, "_launch", side_effect=AssertionError("unexpected training")
        ):
            outputs = inspection.plot_saved_comparisons(self.preparation)
        self.assertEqual(len(outputs), 1)
        metadata = json.loads((outputs[0] / "comparison.json").read_text())
        self.assertEqual(
            set(metadata["checkpoints"]),
            {self.run_path(name).name for name in ("lsno", "sno", "fno")},
        )
        self.assertTrue(
            all(
                Path(value).name.startswith("best-epoch=")
                for value in metadata["checkpoints"].values()
            )
        )
        self.assertTrue((outputs[0] / "channel-000.png").is_file())

    def test_saved_run_plots_without_training(self):
        """This test aims to verify that plot_saved_run plots a saved model without training.

        Test ID: CR18
        Given: A completed LSNO run with metrics and its validation-selected checkpoint.
        When: Regenerate its plots on CPU.
        Expect: The loss and trajectory PNGs exist and no worker is launched.
        Why: Existing training results must be inspectable without repeating training.
        """
        directory = self.run_path("lsno")
        with patch.object(
            runtime, "_launch", side_effect=AssertionError("unexpected training")
        ):
            result = inspection.plot_saved_run(directory, trajectories_per_role=1)
        self.assertEqual(result, directory / "plots")
        self.assertTrue((result / "loss.png").is_file())
        self.assertTrue(
            (result / "predictions/val/trajectory-000-channel-000.png").is_file()
        )

    def test_inspection_images_include_prediction_errors(self):
        """This test aims to verify that inspection images request signed error panels.

        Test ID: CR19
        Given: A saved LSNO checkpoint and one train and validation trajectory.
        When: Generate the inspection figures.
        Expect: Each plot includes model prediction minus numerical solution.
        Why: Field errors must be visible alongside the numerical and predicted fields.
        """
        directory = self.run_path("lsno")
        settings = load_experiment(directory / "config.json")
        case = run_data._load_case(settings)
        with patch.object(
            run_plots,
            "plot_rollout_comparison",
            wraps=run_plots.plot_rollout_comparison,
        ) as plot:
            inspection._inspection_images(settings, case, directory, 1, device="cpu")
        self.assertEqual(plot.call_count, 2)
        self.assertTrue(all(call.kwargs["show_error"] for call in plot.call_args_list))

    def test_saved_model_comparison_includes_signed_error_panels(self):
        """This test aims to verify that saved model comparisons show signed errors.

        Test ID: CR33
        Given: Completed models evaluated on the same test trajectory.
        When: Generate the saved comparison figure.
        Expect: Each model's error panel contains prediction minus numerical data.
        Why: Model comparisons should reveal both the magnitude and sign of errors.
        """
        actual_plot = run_plots.plot_rollout_comparison
        checked = []

        def check_plot(reference, predictions, **kwargs):
            figure, axes = actual_plot(reference, predictions, **kwargs)
            self.assertTrue(kwargs["show_error"])
            for row, prediction in enumerate(predictions.values(), start=1):
                np.testing.assert_allclose(
                    axes[row, 1].images[0].get_array(),
                    prediction[0].astype(np.float64) - reference[0].astype(np.float64),
                )
            checked.append(True)
            return figure, axes

        with patch.object(run_plots, "plot_rollout_comparison", side_effect=check_plot):
            inspection.plot_saved_comparisons(self.preparation)
        self.assertTrue(checked)

    def test_comparison_uses_each_models_best_validation_checkpoint(self):
        """This test aims to verify that the final image uses each model's best validation checkpoint.

        Test ID: CR02
        Given: Completed LSNO, SNO and FNO runs with best and last checkpoints.
        When: Read the saved fold comparison provenance.
        Expect: Every model's recorded checkpoint is its best-epoch file.
        Why: Test results must not select checkpoints using test data or the final epoch.
        """
        metadata = json.loads((self.output / "fold-0" / "comparison.json").read_text())
        self.assertEqual(list(metadata["checkpoints"]), ["fno", "lsno", "sno"])
        for model, checkpoint in metadata["checkpoints"].items():
            with self.subTest(model=model):
                self.assertEqual(
                    Path(checkpoint).parent, self.run_path(model) / "checkpoints"
                )
                self.assertTrue(Path(checkpoint).name.startswith("best-epoch="))

    def test_comparison_records_each_models_normalization(self):
        """This test aims to verify that a model comparison records each model's scales.

        Test ID: CR35
        Given: Three normalized models trained on the same fold.
        When: Read the saved multi-model comparison provenance.
        Expect: Each model points to its own saved normalization statistics.
        Why: The physical-unit predictions must be traceable to each checkpoint's scale.
        """
        metadata = json.loads((self.output / "fold-0" / "comparison.json").read_text())
        for model in ("lsno", "sno", "fno"):
            with self.subTest(model=model):
                self.assertEqual(
                    Path(metadata["normalizations"][model]),
                    self.run_path(model) / "normalization.json",
                )

    def test_saved_inspection_reports_scaling(self):
        """This test aims to verify that saved inspection plots report their scaling.

        Test ID: CR36
        Given: A completed normalized LSNO run and its saved scale.
        When: Regenerate its training and validation plots.
        Expect: The messages show the saved scale for normalizing inputs and restoring predictions.
        Why: The plotted fields must be identifiable as physical-unit predictions.
        """
        directory = self.run_path("lsno")
        scale = json.loads((directory / "normalization.json").read_text())["scale"]
        output = StringIO()
        with redirect_stdout(output):
            inspection.plot_saved_run(directory, trajectories_per_role=1)
        messages = output.getvalue()
        self.assertIn(
            f"Normalizing plot histories using per-channel scales {scale}", messages
        )
        self.assertIn(
            f"Denormalizing plot predictions to physical units using per-channel scales {scale}",
            messages,
        )

    def test_saved_comparison_reports_each_models_scaling(self):
        """This test aims to verify that saved comparisons report each model's scaling.

        Test ID: CR37
        Given: Completed normalized LSNO, SNO and FNO runs with saved scales.
        When: Regenerate the fold's multi-model comparison.
        Expect: Each model reports its own input and prediction scaling.
        Why: Each checkpoint's predictions must use its own recorded physical scale.
        """
        output = StringIO()
        with redirect_stdout(output):
            inspection.plot_saved_comparisons(self.preparation)
        messages = output.getvalue()
        for model in ("lsno", "sno", "fno"):
            with self.subTest(model=model):
                scale = json.loads(
                    (self.run_path(model) / "normalization.json").read_text()
                )["scale"]
                self.assertIn(
                    f"model={model}] Normalizing comparison histories using per-channel scales {scale}",
                    messages,
                )
                self.assertIn(
                    f"model={model}] Denormalizing comparison predictions to physical units using per-channel scales {scale}",
                    messages,
                )

    def test_comparison_uses_only_saved_test_group(self):
        """This test aims to verify that the comparison uses a test trajectory from the saved fold.

        Test ID: CR03
        Given: Completed model runs using a saved group-based split.
        When: Read the comparison's test identity and the inspection identities.
        Expect: The test record belongs to the fold and its group is absent from both inspection roles.
        Why: Selecting the comparison image must not leak its trajectory into training or validation.
        """
        metadata = json.loads((self.output / "fold-0" / "comparison.json").read_text())
        test_record = metadata["test_record"]
        for model in ("lsno", "sno", "fno"):
            inspection = json.loads(
                (
                    self.run_path(model) / "plots" / "predictions" / "inspection.json"
                ).read_text()
            )
            train = inspection["records"]["train"][0]
            val = inspection["records"]["val"][0]
            self.assertNotEqual(test_record["group_id"], train["group_id"])
            self.assertNotEqual(test_record["group_id"], val["group_id"])
        settings = load_comparison(self.path, case_index=0)["experiment"]
        case = comparisons._comparison_case(settings, 0, 1)
        self.assertEqual(test_record["record_id"], case.test.record_ids[0])

    def test_models_inspect_the_same_train_and_validation_records(self):
        """This test aims to verify that all models inspect the same records within each role.

        Test ID: CR11
        Given: LSNO, SNO and FNO trained on the same saved fold.
        When: Read their train and validation inspection identities.
        Expect: All three runs identify the same record for each role.
        Why: Visual comparisons should use matching numerical trajectories.
        """
        identities = []
        for model in ("lsno", "sno", "fno"):
            path = self.run_path(model) / "plots" / "predictions" / "inspection.json"
            records = json.loads(path.read_text())["records"]
            identities.append(
                (records["train"][0]["record_id"], records["val"][0]["record_id"])
            )
        self.assertEqual(len(set(identities)), 1)

    def test_each_model_run_records_source_revisions(self):
        """This test aims to verify that each model run records the requested source revisions.

        Test ID: CR13
        Given: A comparison started with Datum and operatorbench revision identifiers.
        When: Read the provenance of each completed model run.
        Expect: Each run records both supplied identifiers.
        Why: All model results must identify the code used to produce them.
        """
        expected = {"datum": "datum-test", "operatorbench": "operator-test"}
        for model in ("lsno", "sno", "fno"):
            with self.subTest(model=model):
                metadata = json.loads((self.run_path(model) / "run.json").read_text())
                self.assertEqual(metadata["source_revisions"], expected)

    def test_resume_rejects_a_missing_completed_result(self):
        """This test aims to verify that resume requires a completed run's test result.

        Test ID: CR14
        Given: A completed FNO run whose result file has been removed.
        When: Resume the model within the comparison.
        Expect: A FileNotFoundError identifies the missing completed run result.
        Why: A comparison must not treat an incomplete saved run as a complete result.
        """
        directory = self.run_path("fno")
        settings = load_experiment(directory / "config.json")
        result = directory / "result.json"
        backup = directory / "result.backup"
        result.rename(backup)
        try:
            with self.assertRaisesRegex(
                FileNotFoundError, "missing completed run result"
            ):
                comparisons._comparison_run(
                    settings, 0, resume=True, source_revisions=None
                )
        finally:
            backup.rename(result)

    def test_final_comparison_image_is_saved(self):
        """This test aims to verify that the fold comparison is saved as a PNG.

        Test ID: CR04
        Given: Three models evaluated on the first test trajectory of fold zero.
        When: Finish the comparison.
        Expect: The fold output contains a PNG for channel zero.
        Why: The numerical solution and all model predictions must be inspectable together.
        """
        path = self.output / "fold-0" / "channel-000.png"
        self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_resume_reuses_completed_model_runs(self):
        """This test aims to verify that resuming a comparison does not retrain completed models.

        Test ID: CR05
        Given: A comparison whose three model runs have completed.
        When: Resume it with unchanged settings.
        Expect: No new model training starts.
        Why: An interrupted image stage must not require repeating completed training.
        """
        with (
            patch.object(
                comparisons,
                "run_experiment",
                side_effect=AssertionError("unexpected training"),
            ),
            patch.object(comparisons, "_inspection_images"),
            patch.object(comparisons, "_comparison_images"),
        ):
            self.assertEqual(
                comparisons.run_comparison(self.path, 0, resume=True), self.output
            )

    def test_resume_rejects_older_plan_without_retraining(self):
        """This test aims to verify that resume rejects a saved plan using an earlier schema.

        Test ID: CR16
        Given: Completed model checkpoints and a saved plan with the earlier model section.
        When: Resume the campaign with its current canonical configuration layout.
        Expect: A plan mismatch is reported before starting training.
        Why: Resume requires the exact current declaration instead of guessing a legacy migration.
        """
        plan_path = self.output / "plan.json"
        original = plan_path.read_text()
        try:
            saved = json.loads(original)
            run_settings = json.loads(
                (self.run_path("lsno") / "config.json").read_text()
            )
            saved["configuration"]["experiment"]["model"] = run_settings["model"]
            old_parameters = deepcopy(run_settings["model"]["parameters"])
            for name in ("channels_per_frame", "grid_size", "train_grid_size"):
                old_parameters[name] = None
            saved["configuration"]["comparison"]["model_parameters"][
                "lsno"
            ] = old_parameters
            plan_path.write_text(json.dumps(saved))
            with (
                patch.object(
                    comparisons,
                    "run_experiment",
                    side_effect=AssertionError("unexpected training"),
                ),
                patch.object(comparisons, "_inspection_images"),
                patch.object(comparisons, "_comparison_images"),
            ):
                with self.assertRaisesRegex(
                    ValueError, "comparison settings.*saved plan"
                ):
                    comparisons.run_comparison(self.path, 0, resume=True)
        finally:
            plan_path.write_text(original)

    def test_resume_rejects_changed_comparison_plan(self):
        """This test aims to verify that resume rejects changes to the comparison plan.

        Test ID: CR06
        Given: A completed comparison and a changed trajectory image count.
        When: Resume using the altered configuration.
        Expect: A ValueError reports that the plan changed.
        Why: Saved outputs must not be silently mixed with a different request.
        """
        config = small_comparison(self.root)
        config["visualization"]["trajectories_per_role"] = 2
        changed = self.root / "changed.json"
        changed.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "comparison settings.*saved plan"):
            comparisons.run_comparison(changed, 0, resume=True)

    def test_each_selected_fold_runs_models_in_configured_order(self):
        """This test aims to verify that each selected fold runs the configured model sequence.

        Test ID: CR07
        Given: Five saved folds and the default LSNO, SNO, FNO sequence.
        When: Coordinate the comparison with training and plotting replaced by recorded calls.
        Expect: Each fold starts LSNO, SNO and FNO in order and gets one comparison.
        Why: Array jobs must carry out every selected model and fold once in a predictable order.
        """
        config = small_comparison(self.root)
        config["run"]["name"] = "five-folds"
        config["data"]["cases"][0]["artifact_path"] = str(self.root / "five-fold-data")
        config["data"]["cases"][0]["split"]["n_splits"] = 5
        config["data"]["cases"][0]["source"]["n_records"] = 10
        config["data"]["cases"][0]["folds"] = [0, 1, 2, 3, 4]
        path = self.root / "five-folds.json"
        path.write_text(json.dumps(config))
        trained, compared = [], []

        def train(settings, case_index, **kwargs):
            trained.append((settings["run"]["fold"], settings["model"]["model"]))
            return self.root / "unused"

        def compare(case, models, output):
            compared.append((case.fold, case.test.group_ids[0], list(models)))

        with (
            patch.object(comparisons, "_comparison_run", side_effect=train),
            patch.object(comparisons, "_inspection_images"),
            patch.object(comparisons, "_loss_plot"),
            patch.object(comparisons, "_comparison_images", side_effect=compare),
        ):
            comparisons.run_comparison(path, 0)
        expected = [
            (fold, model) for fold in range(5) for model in ("lsno", "sno", "fno")
        ]
        self.assertEqual(trained, expected)
        self.assertEqual([value[0] for value in compared], [0, 1, 2, 3, 4])
        self.assertTrue(all(value[2] == ["lsno", "sno", "fno"] for value in compared))

    def test_each_fold_is_compared_after_all_its_models_finish(self):
        """This test aims to verify that each fold is compared after its models finish.

        Test ID: CR34
        Given: Two folds and the configured LSNO, SNO and FNO models.
        When: Run the case with training and rendering recorded as events.
        Expect: Each fold trains all three models, then saves its own comparison,
            before the next fold starts.
        Why: A fold's comparison must include every configured model and use its
            own test trajectory.
        """
        config = small_comparison(self.root)
        config["run"]["name"] = "comparison-order"
        config["data"]["cases"][0]["artifact_path"] = str(
            self.root / "comparison-order-data"
        )
        config["data"]["cases"][0]["folds"] = [0, 1]
        path = self.root / "comparison-order.json"
        path.write_text(json.dumps(config))
        events = []

        def train(settings, case_index, **kwargs):
            events.append(
                ("train", settings["run"]["fold"], settings["model"]["model"])
            )
            return self.root / "unused"

        def compare(case, models, output):
            events.append(("compare", case.fold, output.name))

        with (
            patch.object(comparisons, "_comparison_run", side_effect=train),
            patch.object(comparisons, "_inspection_images"),
            patch.object(comparisons, "_loss_plot"),
            patch.object(comparisons, "_comparison_images", side_effect=compare),
        ):
            comparisons.run_comparison(path, 0)

        self.assertEqual(
            events,
            [
                ("train", 0, "lsno"),
                ("train", 0, "sno"),
                ("train", 0, "fno"),
                ("compare", 0, "fold-0"),
                ("train", 1, "lsno"),
                ("train", 1, "sno"),
                ("train", 1, "fno"),
                ("compare", 1, "fold-1"),
            ],
        )

    def test_selected_folds_use_their_own_test_groups(self):
        """This test aims to verify that distinct cyclic folds select distinct test groups.

        Test ID: CR12
        Given: The saved three-fold group split used by the comparison.
        When: Load folds zero and one.
        Expect: Their selected first test groups are different.
        Why: The comparison for each fold must use that fold's own test membership.
        """
        settings = load_comparison(self.path, case_index=0)["experiment"]
        settings["data"]["cases"][0]["folds"] = [0, 1]
        first = comparisons._comparison_case(settings, 0, 1)
        second = comparisons._comparison_case(settings, 1, 1)
        self.assertNotEqual(first.test.group_ids[0], second.test.group_ids[0])

    def test_rejects_image_count_larger_than_a_saved_role(self):
        """This test aims to verify that the requested image count fits the saved role.

        Test ID: CR08
        Given: Two trajectories per role and a request to plot three per role.
        When: Start the comparison.
        Expect: A ValueError identifies the training role before any model runs.
        Why: The runner must not silently plot fewer trajectories than requested.
        """
        config = small_comparison(self.root)
        config["run"]["name"] = "too-many"
        config["visualization"]["trajectories_per_role"] = 3
        path = self.root / "too-many.json"
        path.write_text(json.dumps(config))
        with patch.object(comparisons, "_comparison_run") as train:
            with self.assertRaisesRegex(ValueError, "train has 2 trajectories"):
                comparisons.run_comparison(path, 0)
        train.assert_not_called()

    def test_prediction_uses_only_the_initial_history(self):
        """This test aims to verify that plotting forecasts never reads future target frames.

        Test ID: CR09
        Given: Two trajectories with equal initial history and different future frames.
        When: Forecast each trajectory with the same deterministic model.
        Expect: Both predicted trajectories are identical.
        Why: Future numerical data must not enter the model's autoregressive input.
        """

        class CopyLast(torch.nn.Module):
            def forward(self, values):
                return values[:, -1:]

        first = torch.ones((4, 2, 2, 1))
        second = first.clone()
        second[2:] = 100
        prediction = predict_trajectory(CopyLast(), torch.device("cpu"), first, 2)
        other = predict_trajectory(CopyLast(), torch.device("cpu"), second, 2)
        np.testing.assert_array_equal(prediction, other)

    def test_model_parameters_are_validated_before_training_starts(self):
        """This test aims to verify that incompatible model inputs fail before training.

        Test ID: CR10
        Given: An FNO override with one input channel for a two-frame scalar history.
        When: Start a comparison including FNO.
        Expect: A ValueError identifies the input-channel mismatch before any model runs.
        Why: A late architecture error must not waste completed training of earlier models.
        """
        config = small_comparison(self.root)
        config["run"]["name"] = "invalid-model"
        config["models"]["fno"]["in_channels"] = 1
        path = self.root / "invalid-model.json"
        path.write_text(json.dumps(config))
        with patch.object(comparisons, "_comparison_run") as train:
            with self.assertRaisesRegex(ValueError, "input channels"):
                comparisons.run_comparison(path, 0)
        train.assert_not_called()


class FoldExecutionFilterTests(unittest.TestCase):
    def test_unstarted_fold_resumes_without_rewriting_the_full_plan(self):
        """A fallback fold and a subsequent fold use one preparation and saved plan."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            config = small_comparison(root)
            case = config["data"]["cases"][0]
            case.update(folds=list(range(5)))
            case["split"]["n_splits"] = 5
            case["source"]["n_records"] = 10
            config["models"] = {"lsno": config["models"]["lsno"]}
            path = root / "five-folds.json"
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "configured folds"):
                comparisons.run_comparison(path, 0, only_fold=5)
            self.assertFalse(Path(case["artifact_path"]).exists())
            output = comparisons.run_comparison(path, 0, only_fold=0)
            plan = (output / "plan.json").read_bytes()
            saved_case = json.loads(plan)["configuration"]["experiment"]["data"]["cases"][0]
            self.assertEqual(saved_case["folds"], list(range(5)))
            first = json.loads((output / "fold-0" / "comparison.json").read_text())
            checkpoint = Path(first["checkpoints"]["lsno"])
            stamp = checkpoint.stat().st_mtime_ns
            self.assertFalse((output / "fold-1").exists())
            comparisons.run_comparison(path, 0, only_fold=1, resume=True)
            second = json.loads((output / "fold-1" / "comparison.json").read_text())
            self.assertEqual(second["fold"], 1)
            self.assertNotEqual(first["test_record"], second["test_record"])
            self.assertEqual(checkpoint.stat().st_mtime_ns, stamp)
            self.assertEqual((output / "plan.json").read_bytes(), plan)
            self.assertFalse((output / "fold-2").exists())

    def test_filter_is_for_selected_case_training_only(self):
        with (
            patch.object(sys, "argv", ["runner", "config.json", "0", "--only-fold", "0"]),
            patch.object(comparisons, "run_comparison") as run,
            redirect_stdout(StringIO()),
        ):
            runner.main()
        run.assert_called_once_with("config.json", 0, resume=False, source_revisions=None, only_fold=0)
        for flags in (["config.json"], ["--plot-run", "output"], ["--worker", "fit", "--run-dir", "output"]):
            with (
                self.subTest(flags=flags),
                patch.object(sys, "argv", ["runner", *flags, "--only-fold", "0"]),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                runner.main()


class LossSeriesTests(unittest.TestCase):
    def test_plot_saved_run_rejects_an_alias_to_another_fold(self):
        """This test aims to verify that saved-run plotting rejects an alias to another fold.

        Test ID: CR32
        Given: A fold-zero run path links to a fold-one run in the same problem.
        When: Request saved-run plots through the alias.
        Expect: ValueError occurs before loading any data or checkpoint.
        Why: Plotting must not silently use the linked fold's saved model.
        """
        with tempfile.TemporaryDirectory() as temporary:
            preparation = Path(temporary) / "problem"
            other = preparation / "runs" / "fold-1"
            other.mkdir(parents=True)
            alias = preparation / "runs" / "fold-0"
            alias.symlink_to(other)
            settings = selected_settings(
                preparation,
                case_name="problem",
                run_name="fold-1",
                fold=1,
            )
            with (
                patch.object(inspection, "load_experiment", return_value=settings),
                patch.object(inspection, "_load_case") as load,
            ):
                with self.assertRaisesRegex(ValueError, "run directory must match"):
                    inspection.plot_saved_run(alias, trajectories_per_role=1)
            load.assert_not_called()

    def test_saved_comparisons_reject_run_link_to_another_problem(self):
        """This test aims to verify that saved comparisons reject an unrelated linked run.

        Test ID: CR31
        Given: Problem A's runs directory links to a completed run for problem B.
        When: Discover saved models for problem A.
        Expect: A ValueError identifies the mismatched problem directory.
        Why: The comparison must not load another problem's trained model.
        """
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            problem_a = root / "a"
            problem_b = root / "b"
            other = problem_b / "runs" / "trained"
            other.mkdir(parents=True)
            (other / "run.json").write_text('{"status": "completed"}')
            (problem_a / "runs").mkdir(parents=True)
            (problem_a / "runs" / "linked").symlink_to(other)
            settings = selected_settings(problem_b, case_name="b", run_name="trained")
            with patch.object(inspection, "load_experiment", return_value=settings):
                with self.assertRaisesRegex(ValueError, "run data path does not match"):
                    inspection.plot_saved_comparisons(problem_a)

    def test_failed_gif_save_preserves_existing_file(self):
        """This test aims to verify that a failed GIF render preserves the saved animation.

        Test ID: CR30
        Given: An existing GIF and a writer that fails on its first frame.
        When: Save a replacement animation.
        Expect: The error propagates and the original file remains unchanged.
        Why: An interrupted render must not replace a usable previous result.
        """

        class Writer:
            def __init__(self, fps):
                pass

            def saving(self, figure, path, dpi):
                return nullcontext()

            def grab_frame(self):
                raise RuntimeError("render failed")

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "forecast.gif"
            path.write_bytes(b"previous")
            with patch("matplotlib.animation.PillowWriter", Writer):
                with self.assertRaisesRegex(RuntimeError, "render failed"):
                    save_rollout_gif(
                        np.zeros((1, 2, 2)),
                        np.ones((1, 2, 2)),
                        path,
                        first_frame=10,
                        model_name="LSNO",
                    )
            self.assertEqual(path.read_bytes(), b"previous")

    def test_saved_comparisons_separate_folds_and_histories(self):
        """This test aims to verify that saved comparisons group compatible forecasts.

        Test ID: CR28
        Given: Completed runs from two folds and two history lengths, and one active run.
        When: Compare the saved models.
        Expect: Each fold and history has its own image, and the active run is omitted.
        Why: Models must share a test trajectory and forecast origin in a comparison.
        """
        with tempfile.TemporaryDirectory() as temporary:
            preparation = Path(temporary) / "problem"
            settings_by_name = {}
            for name, fold, history, status in (
                ("a", 0, 10, "completed"),
                ("b", 0, 10, "completed"),
                ("c", 1, 10, "completed"),
                ("d", 0, 5, "completed"),
                ("active", 0, 10, "running"),
            ):
                directory = preparation / "runs" / name
                directory.mkdir(parents=True)
                (directory / "run.json").write_text(json.dumps({"status": status}))
                settings_by_name[name] = selected_settings(
                    preparation,
                    case_name="problem",
                    run_name=name,
                    fold=fold,
                    history=history,
                    frames=50,
                )
                settings_by_name[name]["model"] = {"model": "lsno"}
            groups = []

            def compare(case, models, output, *, device):
                groups.append((output.name, set(models)))

            with (
                patch.object(
                    inspection,
                    "load_experiment",
                    side_effect=lambda path: settings_by_name[path.parent.name],
                ),
                patch.object(inspection, "verify_run"),
                patch.object(inspection, "_load_case", return_value=object()),
                patch.object(inspection, "_checkpoint", return_value=Path("best.ckpt")),
                patch.object(inspection, "_comparison_images", side_effect=compare),
            ):
                inspection.plot_saved_comparisons(preparation)
        self.assertEqual(
            groups,
            [
                ("fold-0-history-5-frames-50", {"d"}),
                ("fold-0-history-10-frames-50", {"a", "b"}),
                ("fold-1-history-10-frames-50", {"c"}),
            ],
        )

    def test_plot_comparison_command_uses_problem_directory(self):
        """This test aims to verify that the comparison command uses the selected problem.

        Test ID: CR29
        Given: A problem directory and the CPU plotting option.
        When: Run the saved comparison entry point.
        Expect: plot_saved_comparisons receives that directory and device.
        Why: The command must compare the requested problem without launching training.
        """
        arguments = [
            "operatorbench",
            "--plot-comparison",
            "/tmp/problem",
            "--plot-device",
            "cpu",
        ]
        with (
            patch.object(sys, "argv", arguments),
            patch.object(inspection, "plot_saved_comparisons", return_value=[]) as plot,
        ):
            runner.main()
        plot.assert_called_once_with(Path("/tmp/problem"), device="cpu")

    def test_gif_animates_prediction_and_signed_error(self):
        """This test aims to verify that GIF frames use matching predictions and errors.

        Test ID: CR27
        Given: Two numerical frames and different predictions at both times.
        When: Render the forecast GIF.
        Expect: Each frame contains the numerical field, prediction and prediction minus numerical field.
        Why: The animation must show the actual forecast and error at every time.
        """
        reference = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])
        prediction = np.array([[[2.0, 4.0]], [[1.0, 7.0]]])
        captured = []

        class Writer:
            def __init__(self, fps):
                self.figure = None

            def saving(self, figure, path, dpi):
                self.figure = figure
                return nullcontext()

            def grab_frame(self):
                captured.append(
                    [np.array(axis.images[0].get_array()) for axis in self.figure.axes]
                )

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("matplotlib.animation.PillowWriter", Writer),
        ):
            save_rollout_gif(
                reference,
                prediction,
                Path(temporary) / "forecast.gif",
                first_frame=10,
                model_name="LSNO",
            )
        self.assertEqual(len(captured), 2)
        for step, panels in enumerate(captured):
            np.testing.assert_array_equal(panels[0], reference[step])
            np.testing.assert_array_equal(panels[1], prediction[step])
            np.testing.assert_array_equal(panels[2], prediction[step] - reference[step])

    def test_plot_saved_run_checks_preparation_before_loading_data(self):
        """This test aims to verify that plot_saved_run checks saved data before loading.

        Test ID: CR24
        Given: A run whose saved preparation cannot be verified.
        When: Request its saved plots.
        Expect: The verification error propagates and no data are loaded or generated.
        Why: A plotting command must never silently recreate a missing dataset.
        """
        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(inspection, "load_experiment", return_value={}),
                patch.object(inspection, "_check_run_directory"),
                patch.object(
                    inspection,
                    "verify_run",
                    side_effect=FileNotFoundError("missing preparation"),
                ),
                patch.object(inspection, "_load_case") as load,
            ):
                with self.assertRaisesRegex(FileNotFoundError, "missing preparation"):
                    inspection.plot_saved_run(temporary, trajectories_per_role=1)
        load.assert_not_called()

    def test_plot_saved_run_rejects_a_locked_run(self):
        """This test aims to verify that plot_saved_run does not modify an active run's plots.

        Test ID: CR22
        Given: A model run whose coordinator holds the run lock, with valid settings/path checks stubbed.
        When: Request plots for that run.
        Expect: A RuntimeError reports that another coordinator is using the run.
        Why: Plotting and training must not publish conflicting images and provenance.
        """
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with (
                runtime._run_lock(directory),
                patch.object(inspection, "load_experiment", return_value={}),
                patch.object(inspection, "_check_run_directory"),
            ):
                with self.assertRaisesRegex(RuntimeError, "another coordinator"):
                    inspection.plot_saved_run(directory, trajectories_per_role=1)

    def test_plot_command_uses_requested_run_and_device(self):
        """This test aims to verify that the plot command passes its options to plot_saved_run.

        Test ID: CR23
        Given: A saved run path, a trajectory count of two and the CPU device.
        When: Run the plotting entry point.
        Expect: plot_saved_run receives the path, count and device.
        Why: Plot-only jobs must use the selected checkpoint directory and resource settings.
        """
        arguments = [
            "operatorbench",
            "--plot-run",
            "/tmp/run",
            "--trajectories-per-role",
            "2",
            "--plot-device",
            "cpu",
        ]
        with (
            patch.object(sys, "argv", arguments),
            patch.object(inspection, "plot_saved_run") as plot,
        ):
            runner.main()
        plot.assert_called_once_with(
            Path("/tmp/run"), trajectories_per_role=2, device="cpu"
        )

    def test_resumed_epoch_replaces_previous_metrics(self):
        """This test aims to verify that resumed epoch metrics replace older values.

        Test ID: CR20
        Given: An initial log for epochs zero and one and a resumed log for epoch one.
        When: Read the saved metric series.
        Expect: Epoch zero stays and epoch one uses the resumed values.
        Why: A restarted epoch must not appear twice or show stale measurements.
        """
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            columns = (
                "epoch",
                "train/task_per_step",
                "val/task_per_step",
                "val/relative_l2_full",
            )
            for version, rows in (
                (0, [(0, 4, 5, 6), (1, 3, 4, 5)]),
                (1, [(1, 2, 3, 4)]),
            ):
                path = directory / "metrics" / f"version_{version}" / "metrics.csv"
                path.parent.mkdir(parents=True)
                with path.open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(columns)
                    writer.writerows(rows)
            series = run_plots.loss_series(directory)
        self.assertEqual(series["train/task_per_step"], {0: 4.0, 1: 2.0})

    def test_plots_are_created_before_test_evaluation(self):
        """This test aims to verify that training plots are saved before test evaluation.

        Test ID: CR21
        Given: A completed training stage and a request for one inspection trajectory.
        When: Execute the remaining model-run stages.
        Expect: The loss and inspection plots are requested before the test worker.
        Why: Readers need the training results even if the later test stage fails.
        """
        events = []

        def launch(directory, stage, **kwargs):
            events.append(stage)
            if stage == "test":
                kwargs["output"].write_text('{"metrics": {}}')

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            settings = {"pretraining": {"enabled": False}}
            with (
                patch.object(execution, "_launch", side_effect=launch),
                patch.object(
                    execution,
                    "_loss_plot",
                    side_effect=lambda *args: events.append("loss"),
                ),
                patch.object(execution, "_load_case", return_value=object()),
                patch.object(
                    execution,
                    "_inspection_images",
                    side_effect=lambda *args: events.append("images"),
                ),
                patch.object(
                    execution, "_checkpoint", return_value=directory / "best.ckpt"
                ),
            ):
                execution._execute(
                    settings, directory, resume=False, inspection_count=1
                )
        self.assertEqual(events, ["fit", "loss", "images", "test"])


if __name__ == "__main__":
    unittest.main()
