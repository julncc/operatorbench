"""Exercise the server Well driver against complete official native populations."""

import csv
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from datum.sources.well import WellCollection
from operatorbench.data.case_data import load_source_case
from operatorbench.experiments import run_data, runtime
from operatorbench.experiments.experiment_config import (
    load_comparison,
    selected_case,
)
from operatorbench.experiments.run_models import _checkpoint
from operatorbench.inference.prediction import (
    predict_trajectory,
    restore_prediction_model,
)
from operatorbench.models.model_config import build_model

from test_well_baseline import baseline_spec, raw_bytes
from test_trajectories import write_well_fixture

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "train_well.py"
SCRIPT_SPEC = importlib.util.spec_from_file_location("train_well_example", SCRIPT)
train_well = importlib.util.module_from_spec(SCRIPT_SPEC)
SCRIPT_SPEC.loader.exec_module(train_well)


def header_collection(root, dataset, frames=5):
    """Declare native shard headers independently of model and collection readers."""
    for role in ("train", "valid", "test"):
        path = root / "data" / role / "part-0.h5"
        path.parent.mkdir(parents=True)
        with h5py.File(path, "w") as handle:
            handle.attrs["dataset_name"] = dataset
            handle.create_dataset("dimensions/time", data=np.arange(frames))
    return root


def restored_best_model(settings, directory):
    """Restore the declared validation-selected weights with their saved dynamic scales."""
    return restore_prediction_model(
        build_model(settings["model"]),
        _checkpoint(settings, directory),
        "cpu",
        normalization="max_abs",
    )


def small_model_parameters():
    """Use inexpensive real operators that fit both native 2x3 test grids."""
    return {
        "fno": {"hidden_channels": 2, "n_modes": [2, 2], "n_layers": 1},
        "sno": {"hidden_channels": 2, "n_layers": 1, "shears": []},
        "lsno": {
            "core_width": 2,
            "core_layers": 1,
            "shears": [],
            "warp_flows": 1,
            "warp_width": 2,
            "warp_modes": 1,
            "warp_layers": 1,
            "warp_sigma": 0.1,
            "warp_steps": 0,
        },
    }


class WellDriverConfigurationTests(unittest.TestCase):
    def test_dataset_inputs_preserve_native_channel_meaning(self):
        """This test aims to verify that each Well configuration has its native fields.

        Test ID: WRUN01
        Given: Five-frame native headers for each supported physical problem and history two.
        When: Build the two independent three-model campaigns with one-step training.
        Expect: TRL selects density/pressure/velocity and Helmholtz selects pressure plus its static mask.
        Why: Every compared model must forecast the same declared native physical fields.
        """
        declarations = (
            (
                "turbulent_radiative_layer_2D",
                ["density", "pressure", "velocity"],
                [],
                4,
            ),
            ("helmholtz_staircase", ["pressure_re", "pressure_im"], ["mask"], 2),
        )
        with tempfile.TemporaryDirectory(prefix="well-script-config-") as temporary:
            root = Path(temporary)
            for dataset, fields, static, _ in declarations:
                with self.subTest(dataset=dataset):
                    source = header_collection(root / dataset, dataset)
                    configuration = train_well.build_configuration(
                        dataset,
                        source,
                        root / "runs" / dataset,
                        history=2,
                        rollout_steps=1,
                        accelerator="cpu",
                    )
                    case = configuration["data"]["cases"][0]
                    self.assertEqual(case["source"]["dataset_name"], dataset)
                    self.assertEqual(case["task"]["fields"], fields)
                    self.assertEqual(case["task"].get("static_fields", []), static)
                    self.assertEqual(case["task"]["frames"], 5)
                    self.assertEqual(
                        tuple(configuration["models"]), ("fno", "sno", "lsno")
                    )

    def test_cli_persists_requested_transport_pretraining_epochs(self):
        """This test aims to verify that the Well CLI enables the requested LSNO transport stage.

        Test ID: WRUN28
        Given: Native headers for both problems and a request for three pretraining epochs.
        When: Write both campaign configurations without starting models.
        Expect: Both resolved campaigns enable three transport epochs and no training is launched.
        Why: The server script must expose pretraining without manual configuration edits.
        """
        with tempfile.TemporaryDirectory(prefix="well-script-pretrain-") as temporary:
            root = Path(temporary)
            data_root, output = root / "datasets", root / "runs"
            for dataset in train_well.DATASETS:
                header_collection(data_root / dataset, dataset)
            arguments = [
                str(SCRIPT),
                "--data-root",
                str(data_root),
                "--output-root",
                str(output),
                "--history",
                "2",
                "--rollout-steps",
                "1",
                "--accelerator",
                "cpu",
                "--pretrain-epochs",
                "3",
                "--seeds",
                "17",
                "--write-configs-only",
            ]
            with (
                patch("sys.argv", arguments),
                patch.object(
                    train_well,
                    "run_dataset",
                    side_effect=AssertionError("unexpected training"),
                ),
            ):
                train_well.main()
            paths = sorted((output / "configs").glob("*/seed-17.json"))
            self.assertEqual(len(paths), 2)
            for path in paths:
                with self.subTest(dataset=path.parent.name):
                    settings = load_comparison(path)["experiment"]
                    self.assertTrue(settings["pretraining"]["enabled"])
                    self.assertEqual(settings["pretraining"]["epochs"], 3)

    def test_cli_rejects_nonpositive_pretraining_epochs_before_writing(self):
        """This test aims to verify that invalid requested pretraining durations leave no artifacts.

        Test ID: WRUN29
        Given: Native Helmholtz headers and zero or negative requested transport epochs.
        When: Request configuration-only generation at a new output path.
        Expect: Epoch validation raises before the output directory is created.
        Why: A rejected transport stage must not reserve an unusable campaign configuration.
        """
        with tempfile.TemporaryDirectory(
            prefix="well-script-pretrain-invalid-"
        ) as temporary:
            root = Path(temporary)
            data_root = root / "datasets"
            header_collection(data_root / "helmholtz_staircase", "helmholtz_staircase")
            for epochs in (0, -1):
                with self.subTest(epochs=epochs):
                    output = root / f"runs-{epochs}"
                    arguments = [
                        str(SCRIPT),
                        "--data-root",
                        str(data_root),
                        "--output-root",
                        str(output),
                        "--dataset",
                        "helmholtz_staircase",
                        "--history",
                        "2",
                        "--rollout-steps",
                        "1",
                        "--pretrain-epochs",
                        str(epochs),
                        "--seeds",
                        "17",
                        "--write-configs-only",
                    ]
                    with (
                        patch("sys.argv", arguments),
                        self.assertRaisesRegex(ValueError, "pretraining.epochs"),
                    ):
                        train_well.main()
                    self.assertFalse(output.exists())

    def test_later_test_shard_cannot_silently_shorten_the_forecast(self):
        """This test aims to verify that configuration checks every native test shard length.

        Test ID: WRUN02
        Given: Five-frame role headers and an additional six-frame shard in the test role.
        When: Build the Helmholtz configuration for complete native trajectories.
        Expect: A ValueError identifies incompatible native frame lengths.
        Why: Choosing the first shard's length would silently truncate part of the evaluation population.
        """
        with tempfile.TemporaryDirectory(prefix="well-script-length-") as temporary:
            root = Path(temporary)
            source = header_collection(root / "raw", "helmholtz_staircase")
            with h5py.File(source / "data" / "test" / "part-1.h5", "w") as handle:
                handle.attrs["dataset_name"] = "helmholtz_staircase"
                handle.create_dataset("dimensions/time", data=np.arange(6))
            with self.assertRaisesRegex(ValueError, "frame|length|time"):
                train_well.build_configuration(
                    "helmholtz_staircase",
                    source,
                    root / "runs",
                    history=2,
                    rollout_steps=1,
                )

    def test_cli_rejects_raw_output_overlap_before_creating_artifacts(self):
        """This test aims to verify that CLI path validation precedes every artifact write.

        Test ID: WRUN11
        Given: Complete native headers and an output root nested inside the selected raw collection.
        When: Request configuration generation without training.
        Expect: Path overlap raises and every native filename and byte remains unchanged.
        Why: Invalid artifact destinations must not contaminate authoritative external data before failing.
        """
        with tempfile.TemporaryDirectory(prefix="well-script-overlap-") as temporary:
            root = Path(temporary)
            data_root = root / "datasets"
            source = header_collection(
                data_root / "helmholtz_staircase", "helmholtz_staircase"
            )
            original = {
                str(path.relative_to(source)): path.read_bytes()
                for path in source.rglob("*")
                if path.is_file()
            }
            arguments = [
                str(SCRIPT),
                "--data-root",
                str(data_root),
                "--output-root",
                str(source / "reports"),
                "--dataset",
                "helmholtz_staircase",
                "--history",
                "2",
                "--rollout-steps",
                "1",
                "--write-configs-only",
            ]
            with patch("sys.argv", arguments):
                with self.assertRaisesRegex(ValueError, "overlap|raw|data_path"):
                    train_well.main()
            actual = {
                str(path.relative_to(source)): path.read_bytes()
                for path in source.rglob("*")
                if path.is_file()
            }
            self.assertEqual(set(actual), set(original))
            for name in original:
                self.assertEqual(actual[name], original[name], name)

    def test_cli_rejects_invalid_settings_before_persisting_configuration(self):
        """This test aims to verify that invalid CLI settings do not persist unusable configs.

        Test ID: WRUN12
        Given: Complete native headers, a new output destination and an impossible zero-epoch request.
        When: Request configuration generation without training.
        Expect: Epoch validation raises before creating the output destination.
        Why: A rejected configuration must not prevent a corrected command from reusing its chosen path.
        """
        with tempfile.TemporaryDirectory(prefix="well-script-invalid-") as temporary:
            root = Path(temporary)
            data_root = root / "datasets"
            header_collection(data_root / "helmholtz_staircase", "helmholtz_staircase")
            output = root / "runs"
            arguments = [
                str(SCRIPT),
                "--data-root",
                str(data_root),
                "--output-root",
                str(output),
                "--dataset",
                "helmholtz_staircase",
                "--history",
                "2",
                "--rollout-steps",
                "1",
                "--epochs",
                "0",
                "--write-configs-only",
            ]
            with patch("sys.argv", arguments):
                with self.assertRaisesRegex(ValueError, "epochs"):
                    train_well.main()
            self.assertFalse(output.exists())

    def test_cli_writes_two_independent_configs_without_starting_training(self):
        """This test aims to verify that configuration-only CLI mode prepares both problems.

        Test ID: WRUN13
        Given: Five-frame native headers for both supported datasets and a new output root.
        When: Invoke the default both-dataset CLI with configuration-only mode.
        Expect: Two valid three-model single-case campaigns are saved without starting training.
        Why: A server command must be reviewable before either problem consumes compute.
        """
        with tempfile.TemporaryDirectory(prefix="well-script-both-") as temporary:
            root = Path(temporary)
            data_root, output = root / "datasets", root / "runs"
            datasets = ("turbulent_radiative_layer_2D", "helmholtz_staircase")
            for dataset in datasets:
                header_collection(data_root / dataset, dataset)
            arguments = [
                str(SCRIPT),
                "--data-root",
                str(data_root),
                "--output-root",
                str(output),
                "--history",
                "2",
                "--rollout-steps",
                "1",
                "--accelerator",
                "cpu",
                "--write-configs-only",
                "--seeds",
                "17",
            ]
            with (
                patch("sys.argv", arguments),
                patch.object(
                    train_well,
                    "run_dataset",
                    side_effect=AssertionError("unexpected training"),
                ) as train,
            ):
                train_well.main()
            train.assert_not_called()
            configurations = sorted((output / "configs").glob("*/seed-17.json"))
            self.assertEqual(
                {path.parent.name for path in configurations}, set(datasets)
            )
            for path in configurations:
                plan = load_comparison(path)
                settings = plan["experiment"]
                self.assertEqual(plan["comparison"]["models"], ["fno", "sno", "lsno"])
                self.assertEqual(len(settings["data"]["cases"]), 1)
                case = settings["data"]["cases"][0]
                dataset = path.parent.name
                self.assertEqual(case["source"]["dataset_name"], dataset)
                self.assertEqual(
                    Path(case["artifact_path"]), output / dataset / "seed-17"
                )
                self.assertFalse((output / dataset).exists())

    def test_cli_rejects_config_directory_symlink_into_raw_before_writing(self):
        """This test aims to verify that CLI raw-data separation resolves config symlinks.

        Test ID: WRUN14
        Given: An external output root whose existing configs symlink points into the raw collection.
        When: Request configuration-only generation for Helmholtz.
        Expect: Resolved-path overlap raises and every native filename and byte remains unchanged.
        Why: Checking only the output root would allow configuration writes to follow a link into raw data.
        """
        with tempfile.TemporaryDirectory(
            prefix="well-script-config-link-"
        ) as temporary:
            root = Path(temporary)
            data_root, output = root / "datasets", root / "runs"
            source = header_collection(
                data_root / "helmholtz_staircase", "helmholtz_staircase"
            )
            original = {
                str(path.relative_to(source)): path.read_bytes()
                for path in source.rglob("*")
                if path.is_file()
            }
            output.mkdir()
            (output / "configs").symlink_to(source, target_is_directory=True)
            arguments = [
                str(SCRIPT),
                "--data-root",
                str(data_root),
                "--output-root",
                str(output),
                "--dataset",
                "helmholtz_staircase",
                "--history",
                "2",
                "--rollout-steps",
                "1",
                "--write-configs-only",
            ]
            with patch("sys.argv", arguments):
                with self.assertRaisesRegex(ValueError, "overlap|raw|data_path"):
                    train_well.main()
            actual = {
                str(path.relative_to(source)): path.read_bytes()
                for path in source.rglob("*")
                if path.is_file()
            }
            self.assertEqual(set(actual), set(original))
            for name in original:
                self.assertEqual(actual[name], original[name], name)

    def test_cli_resumes_existing_campaign_then_starts_unreached_dataset(self):
        """This test aims to verify that CLI resume starts a dataset whose campaign was never reached.

        Test ID: WRUN26
        Given: Native headers for both problems and only the first problem's campaign directory exists.
        When: Invoke the default two-dataset resume command with model execution replaced by an observer.
        Expect: The first campaign receives resume=True and the second receives resume=False.
        Why: An interrupted two-problem command must continue into a previously unstarted problem.
        """
        with tempfile.TemporaryDirectory(
            prefix="well-script-partial-resume-"
        ) as temporary:
            root = Path(temporary)
            data_root, output = root / "datasets", root / "runs"
            datasets = ("turbulent_radiative_layer_2D", "helmholtz_staircase")
            for dataset in datasets:
                header_collection(data_root / dataset, dataset)
            campaign = (
                output
                / datasets[0]
                / "seed-17"
                / "comparisons"
                / "well-history-2-rollout-1-stride-1"
            )
            campaign.mkdir(parents=True)
            calls = []

            def observe(path, **kwargs):
                calls.append((path.parent.name, kwargs["resume"]))
                return output / path.parent.name / "observed-evaluation"

            arguments = [
                str(SCRIPT),
                "--data-root",
                str(data_root),
                "--output-root",
                str(output),
                "--history",
                "2",
                "--rollout-steps",
                "1",
                "--accelerator",
                "cpu",
                "--resume",
                "--seeds",
                "17",
            ]
            with (
                patch("sys.argv", arguments),
                patch.object(train_well, "run_dataset", observe),
                patch.object(
                    train_well,
                    "aggregate_seed_reports",
                    return_value=output / "evaluation",
                ),
            ):
                train_well.main()
            self.assertEqual(calls, [(datasets[0], True), (datasets[1], False)])

    def test_cli_resume_requires_existing_campaign_before_creating_output(self):
        """This test aims to verify that CLI resume fails before writing when no campaign exists.

        Test ID: WRUN27
        Given: Native headers for both problems and a nonexistent output root.
        When: Request two-dataset resume while execution deliberately fails if invoked.
        Expect: FileNotFoundError identifies missing campaigns without creating output or starting training.
        Why: A mistaken resume destination must not become a silently new experiment.
        """
        with tempfile.TemporaryDirectory(
            prefix="well-script-empty-resume-"
        ) as temporary:
            root = Path(temporary)
            data_root, output = root / "datasets", root / "runs"
            for dataset in ("turbulent_radiative_layer_2D", "helmholtz_staircase"):
                header_collection(data_root / dataset, dataset)
            arguments = [
                str(SCRIPT),
                "--data-root",
                str(data_root),
                "--output-root",
                str(output),
                "--history",
                "2",
                "--rollout-steps",
                "1",
                "--accelerator",
                "cpu",
                "--resume",
            ]
            with (
                patch("sys.argv", arguments),
                patch.object(
                    train_well,
                    "run_dataset",
                    side_effect=AssertionError("unexpected training"),
                ) as train,
            ):
                with self.assertRaisesRegex(
                    FileNotFoundError, "no existing.*campaigns"
                ):
                    train_well.main()
            train.assert_not_called()
            self.assertFalse(output.exists())


class WellDriverWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="well-script-workflow-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        environment = patch.dict(
            os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        )
        environment.start()
        cls.addClassCleanup(environment.stop)
        cls.spec = baseline_spec(cls.root)
        cls.native_bytes = raw_bytes(cls.root)
        configuration = train_well.build_configuration(
            "helmholtz_staircase",
            cls.root / "raw",
            cls.root / "runs",
            history=2,
            rollout_steps=1,
            epochs=1,
            batch_size=4,
            accelerator="cpu",
        )
        configuration["models"] = small_model_parameters()
        cls.path = cls.root / "helmholtz.json"
        cls.path.write_text(json.dumps(configuration), encoding="utf-8")
        cls.plan = load_comparison(cls.path)
        cls.test_reads, cls.rendered, cls.metric_labels = {}, [], []
        original_read = WellCollection.read
        original_evaluate = train_well.evaluate_test
        original_plots = train_well._test_plots
        original_metrics = train_well.metric_comparison_figure

        def evaluate(settings, directory, **kwargs):
            label = settings["model"]["model"].upper()
            reads = []

            def observe(collection, identity):
                reads.append(identity)
                return original_read(collection, identity)

            with patch.object(WellCollection, "read", observe):
                output = original_evaluate(settings, directory, **kwargs)
            cls.test_reads[label] = reads
            return output

        def plots(trajectory, predictions, output, index, history, gif_stride):
            cls.rendered.append(
                (
                    trajectory.ref.record_id,
                    {label: values.copy() for label, values in predictions.items()},
                )
            )
            return original_plots(
                trajectory, predictions, output, index, history, gif_stride
            )

        def metrics(description, results, *args, **kwargs):
            cls.metric_labels.append(tuple(results))
            return original_metrics(description, results, *args, **kwargs)

        with (
            patch.object(train_well, "evaluate_test", evaluate),
            patch.object(train_well, "_test_plots", plots),
            patch.object(train_well, "metric_comparison_figure", metrics),
        ):
            cls.output = train_well.run_dataset(
                cls.path, device="cpu", plot_count=1, gif_stride=2
            )
        cls.runs = train_well.campaign_runs(cls.plan)
        cls.by_model = {
            settings["model"]["model"].upper(): (settings, directory, checkpoint)
            for settings, directory, checkpoint in cls.runs
        }
        cls.reports = {
            label: directory / "evaluation"
            for label, (_, directory, _) in cls.by_model.items()
        }
        cls.initial_prediction_exports = list(cls.root.glob("**/predictions/*.npy"))
        settings, directory, _ = cls.runs[0]
        cls.case = load_source_case(
            selected_case(settings),
            0,
            expected=json.loads((directory / "data.json").read_text()),
        )

    def test_evaluation_preserves_every_test_identity(self):
        """This test aims to verify that bounded plots do not bound any model's official test evaluation.

        Test ID: WRUN03
        Given: Two official test trajectories and only one plotted example per model.
        When: Read each actual CPU run's per-trajectory evaluation table and native-read trace.
        Expect: FNO, SNO and LSNO each evaluate both test identities exactly once.
        Why: A figure limit must not turn the complete benchmark into a sampled evaluation.
        """
        expected = [reference.record_id for reference in self.case.membership.test]
        for label, report in self.reports.items():
            with self.subTest(model=label):
                with (report / "per_trajectory.csv").open(newline="") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([row["record_id"] for row in rows], expected)
                self.assertEqual(self.test_reads[label], expected)
                metrics = json.loads((report / "metrics.json").read_text())
                self.assertEqual(metrics["trajectories"], 2)

    def test_metrics_use_complete_physical_forecasts(self):
        """This test aims to verify that every model's complete test metrics use physical values.

        Test ID: WRUN04
        Given: Three validation-best models trained on one-step windows with three test target frames.
        When: Independently restore each model, forecast both records and compute NumPy norms.
        Expect: Complete and per-step errors plus final-frame population diagnostics match all reports.
        Why: Short training windows must not shorten testing or change the units used for comparison.
        """
        for label, (settings, directory, _) in self.by_model.items():
            with self.subTest(model=label):
                model, scale = restored_best_model(settings, directory)
                full, steps, l1, l2 = [], [], [], []
                diagnostics = {
                    name: []
                    for name in ("mean_square", "reference_mean_square", "peak_ratio")
                }
                for index in range(self.case.role_count("test")):
                    values, static = self.case.trajectory("test", index)
                    prediction = predict_trajectory(
                        model,
                        torch.device("cpu"),
                        values,
                        self.case.history,
                        normalization_scale=scale,
                        static_fields=static,
                    ).astype(np.float64)
                    reference = values[self.case.history :].numpy().astype(np.float64)
                    difference = prediction - reference
                    full.append(np.linalg.norm(difference) / np.linalg.norm(reference))
                    l1.append(np.abs(difference).sum())
                    l2.append(np.linalg.norm(difference))
                    diagnostics["mean_square"].append(np.mean(prediction[-1] ** 2))
                    diagnostics["reference_mean_square"].append(
                        np.mean(reference[-1] ** 2)
                    )
                    predicted_peak = np.max(np.abs(prediction[-1]), axis=(0, 1))
                    reference_peak = np.max(np.abs(reference[-1]), axis=(0, 1))
                    diagnostics["peak_ratio"].append(
                        np.mean(predicted_peak / reference_peak)
                    )
                    steps.append(
                        np.linalg.norm(difference.reshape(3, -1), axis=1)
                        / np.linalg.norm(reference.reshape(3, -1), axis=1)
                    )
                report = self.reports[label]
                metrics = json.loads((report / "metrics.json").read_text())
                self.assertEqual(metrics["prediction_units"], "physical")
                self.assertEqual(metrics["forecast_steps"], 3)
                for name, values in (
                    ("full_relative_l2", full),
                    ("l1", l1),
                    ("l2", l2),
                ):
                    np.testing.assert_allclose(
                        metrics[f"{name}_mean"], np.mean(values), rtol=1e-12
                    )
                    np.testing.assert_allclose(
                        metrics[f"{name}_std"], np.std(values), rtol=1e-12
                    )
                for name, values in diagnostics.items():
                    np.testing.assert_allclose(
                        metrics[name], np.mean(values), rtol=1e-12, atol=1e-10
                    )
                    np.testing.assert_allclose(
                        metrics[f"{name}_std"], np.std(values), rtol=1e-12, atol=1e-10
                    )
                with (report / "per_step.csv").open(newline="") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([int(row["forecast_step"]) for row in rows], [1, 2, 3])
                np.testing.assert_allclose(
                    [float(row["relative_l2_mean"]) for row in rows],
                    np.mean(steps, axis=0),
                    rtol=1e-12,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    [float(row["relative_l2_std"]) for row in rows],
                    np.std(steps, axis=0),
                    rtol=1e-12,
                    atol=1e-12,
                )
                result = json.loads((directory / "result.json").read_text())
                self.assertAlmostEqual(
                    metrics["full_relative_l2_mean"],
                    result["test"]["test/relative_l2_full"],
                    places=6,
                )

    def test_field_figures_and_gifs_are_limited_to_selected_examples(self):
        """This test aims to verify that every model saves bounded field figures and GIFs.

        Test ID: WRUN05
        Given: Two pressure channels, two test records and plot_count one for all three models.
        When: Inspect the actual evaluation images and saved per-run loss plots.
        Expect: Each model has two PNGs and two GIFs for only trajectory zero plus its metric/loss plots.
        Why: Complete metric evaluation must remain independent of expensive example rendering.
        """
        for label, report in self.reports.items():
            with self.subTest(model=label):
                self.assertTrue((report / "metrics.png").is_file())
                directory = self.by_model[label][1]
                self.assertTrue((directory / "plots" / "loss.png").is_file())
                figures = list(report.rglob("trajectory-*.png"))
                animations = list(report.rglob("trajectory-*.gif"))
                self.assertEqual(len(figures), 2)
                self.assertEqual(len(animations), 2)
                self.assertTrue(
                    all("trajectory-0000" in path.name for path in figures + animations)
                )

    def test_native_inputs_remain_unchanged_through_training_and_evaluation(self):
        """This test aims to verify that three-model training never rewrites native input data.

        Test ID: WRUN06
        Given: Exact native HDF5 bytes captured before the actual three-model campaign.
        When: Compare the collection after training, testing and all comparisons.
        Expect: Every original native filename and byte remains identical.
        Why: Runtime sanitization and normalization must not mutate authoritative external data.
        """
        self.assertEqual(raw_bytes(self.root), self.native_bytes)

    def test_configuration_uses_official_membership_without_cross_validation(self):
        """This test aims to verify that all compared models retain the official role policy.

        Test ID: WRUN07
        Given: Three resolved model runs from a script-generated native Well campaign.
        When: Read their saved role declarations and source snapshots.
        Expect: Every run selects only official fold zero and has the identical native membership.
        Why: Independently trained models must compare the same original training and held-out records.
        """
        snapshots = []
        for label, (settings, directory, _) in self.by_model.items():
            with self.subTest(model=label):
                case = settings["data"]["cases"][0]
                self.assertEqual(case["split"], {"policy": "official"})
                self.assertEqual(case["folds"], [0])
                snapshots.append(json.loads((directory / "data.json").read_text()))
        self.assertEqual(snapshots[1:], [snapshots[0], snapshots[0]])

    def test_test_forecasts_select_the_validation_best_checkpoint(self):
        """This test aims to verify that every model evaluates its validation-selected checkpoint.

        Test ID: WRUN08
        Given: Three completed CPU model runs declared by the server campaign.
        When: Read each selection policy and evaluation checkpoint path.
        Expect: All three reports identify their own best checkpoint.
        Why: Test data must not select weights or silently replace validation selection with last state.
        """
        for label, (settings, directory, checkpoint) in self.by_model.items():
            with self.subTest(model=label):
                self.assertEqual(settings["run"]["test_checkpoint"], "best")
                metrics = json.loads((self.reports[label] / "metrics.json").read_text())
                self.assertIn("best", metrics["checkpoint"])
                self.assertEqual(directory / metrics["checkpoint"], checkpoint)

    def test_driver_saves_only_training_extrema_for_normalization(self):
        """This test aims to verify that every model fits only dynamic training extrema.

        Test ID: WRUN09
        Given: Training pressure extrema [38,76], a stationary mask and much larger held-out values.
        When: Read each actual run's normalization and checkpoint scale artifacts.
        Expect: All three save max-absolute scale [38,76] and only training record identities.
        Why: Held-out values and static geometry must not enter dynamic normalization fitting.
        """
        expected_ids = [reference.record_id for reference in self.case.membership.train]
        for label, (settings, directory, checkpoint) in self.by_model.items():
            with self.subTest(model=label):
                self.assertEqual(settings["training"]["normalization"], "max_abs")
                statistics = json.loads((directory / "normalization.json").read_text())
                self.assertEqual(statistics["scale"], [38.0, 76.0])
                self.assertEqual(
                    [record["record_id"] for record in statistics["training"]],
                    expected_ids,
                )
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)[
                    "state_dict"
                ]
                torch.testing.assert_close(
                    state["normalization_scale"], torch.tensor([38.0, 76.0])
                )

    def test_z_requested_prediction_export_keeps_every_full_forecast(self):
        """This test aims to verify that optional export saves every model's complete physical predictions.

        Test ID: WRUN10
        Given: A completed three-model campaign with two official test records and three target frames.
        When: Explicitly resume the driver with zero plots and prediction export enabled.
        Expect: Each model writes both physical forecast arrays matching independently restored predictions.
        Why: Exporting results must remain optional without sampling records or saving scaled outputs.
        """
        train_well.run_dataset(
            self.path,
            resume=True,
            device="cpu",
            plot_count=0,
            gif_stride=2,
            save_predictions=True,
        )
        for label, (settings, directory, _) in self.by_model.items():
            with self.subTest(model=label):
                files = sorted(
                    (self.reports[label] / "predictions").glob("trajectory-*.npy")
                )
                self.assertEqual(
                    [path.name for path in files],
                    ["trajectory-0000.npy", "trajectory-0001.npy"],
                )
                model, scale = restored_best_model(settings, directory)
                for index, path in enumerate(files):
                    values, static = self.case.trajectory("test", index)
                    expected = predict_trajectory(
                        model,
                        torch.device("cpu"),
                        values,
                        self.case.history,
                        normalization_scale=scale,
                        static_fields=static,
                    )
                    actual = np.load(path, allow_pickle=False)
                    self.assertEqual(actual.shape, (3, 2, 3, 2))
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)

    def test_three_native_models_finish_with_distinct_run_owned_checkpoints(self):
        """This test aims to verify that native masked training creates three independently owned models.

        Test ID: WRUN15
        Given: FNO, SNO and LSNO trained for one CPU epoch on the same 2x3 pressure-and-mask task.
        When: Inspect their completed run status, architecture declarations and best checkpoint paths.
        Expect: Three separate completed runs predict two dynamic channels with one static input channel.
        Why: A comparison must train the requested architectures rather than reuse or substitute one model.
        """
        self.assertEqual(set(self.by_model), {"FNO", "SNO", "LSNO"})
        self.assertEqual(len({checkpoint for _, _, checkpoint in self.runs}), 3)
        for label, (_, directory, checkpoint) in self.by_model.items():
            with self.subTest(model=label):
                self.assertTrue(checkpoint.is_file())
                self.assertEqual(checkpoint.parent, directory / "checkpoints")
                status = json.loads((directory / "run.json").read_text())
                self.assertEqual(status["status"], "completed")
                architecture = json.loads((directory / "architecture.json").read_text())
                self.assertEqual(architecture["model"], label.lower())
                parameters = architecture["parameters"]
                if label == "FNO":
                    self.assertEqual(parameters["in_channels"], 5)
                    self.assertEqual(parameters["out_channels"], 2)
                else:
                    self.assertEqual(parameters["history"], 2)
                    self.assertEqual(parameters["channels_per_frame"], 2)
                    self.assertEqual(parameters["static_channels"], 1)
                    self.assertEqual(parameters["grid_size"], [2, 3])

    def test_comparison_tables_cover_each_model_and_identical_test_population(self):
        """This test aims to verify that combined reports compare every model on the same complete population.

        Test ID: WRUN16
        Given: Three complete two-record model reports and their combined evaluation directory.
        When: Read the combined summary, trajectory CSV and per-step CSV.
        Expect: All three models contribute two ordered official records and all three forecast steps.
        Why: Aggregate comparison figures must be backed by the same auditable test populations.
        """
        metrics = json.loads((self.output / "metrics.json").read_text())
        self.assertEqual(set(metrics["models"]), {"FNO", "SNO", "LSNO"})
        self.assertEqual(metrics["trajectories"], 2)
        self.assertEqual(metrics["forecast_steps"], 3)
        with (self.output / "per_trajectory.csv").open(newline="") as file:
            trajectories = list(csv.DictReader(file))
        with (self.output / "per_step.csv").open(newline="") as file:
            steps = list(csv.DictReader(file))
        expected_ids = [reference.record_id for reference in self.case.membership.test]
        for label, report in self.reports.items():
            with self.subTest(model=label):
                selected = [row for row in trajectories if row["model"] == label]
                self.assertEqual([row["record_id"] for row in selected], expected_ids)
                selected_steps = [row for row in steps if row["model"] == label]
                self.assertEqual(
                    [int(row["forecast_step"]) for row in selected_steps], [1, 2, 3]
                )
                individual = json.loads((report / "metrics.json").read_text())
                self.assertEqual(
                    metrics["models"][label]["full_relative_l2_mean"],
                    individual["full_relative_l2_mean"],
                )

    def test_matched_comparison_figures_and_gifs_use_all_three_predictions(self):
        """This test aims to verify that comparison PNGs and GIFs receive matched predictions from all models.

        Test ID: WRUN17
        Given: One selected two-channel official test record and three completed per-model forecasts.
        When: Inspect recorded rendering inputs and the actual combined image files.
        Expect: The same record and predictions feed a three-model comparison with two PNGs and GIFs.
        Why: Side-by-side comparisons must not mix trajectory identities or regenerate different forecasts.
        """
        combined = [
            (identity, values) for identity, values in self.rendered if len(values) == 3
        ]
        self.assertEqual(len(combined), 1)
        identity, predictions = combined[0]
        self.assertEqual(identity, self.case.membership.test[0].record_id)
        self.assertEqual(set(predictions), {"FNO", "SNO", "LSNO"})
        for label in predictions:
            original = [
                values[label]
                for record, values in self.rendered
                if record == identity and tuple(values) == (label,)
            ]
            self.assertEqual(len(original), 1)
            np.testing.assert_array_equal(predictions[label], original[0])
        pngs = sorted((self.output / "plots").glob("*.png"))
        gifs = sorted((self.output / "plots").glob("*.gif"))
        self.assertEqual(len(pngs), 2)
        self.assertEqual(len(gifs), 2)
        for path in pngs:
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        for path in gifs:
            self.assertIn(path.read_bytes()[:6], (b"GIF87a", b"GIF89a"))

    def test_comparison_loss_curves_include_each_model_and_metric(self):
        """This test aims to verify that loss comparison artifacts include every trained model.

        Test ID: WRUN18
        Given: Three actual one-epoch runs with saved training and validation histories.
        When: Read the combined loss curve table and PNG.
        Expect: All nine model/metric combinations have finite epoch-zero values and a valid loss image.
        Why: Training behavior must be compared alongside final held-out prediction metrics.
        """
        with (self.output / "loss_curves.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        expected_metrics = {
            "train/task_per_step",
            "val/task_per_step",
            "val/relative_l2_full",
        }
        self.assertEqual(
            {(row["model"], row["metric"]) for row in rows},
            {(label, metric) for label in self.by_model for metric in expected_metrics},
        )
        self.assertTrue(all(int(row["epoch"]) == 0 for row in rows))
        self.assertTrue(all(np.isfinite(float(row["value"])) for row in rows))
        self.assertTrue(
            (self.output / "loss.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        )
        self.assertTrue(
            (self.output / "metrics.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        )

    def test_default_run_removes_example_cache_without_exporting_forecasts(self):
        """This test aims to verify that the default driver removes temporary full prediction caches.

        Test ID: WRUN19
        Given: A completed run that rendered matched examples without requesting prediction exports.
        When: Inspect its initial saved array list and remaining temporary cache directories.
        Expect: No prediction arrays or .plot-predictions directories remain.
        Why: Comparing native full fields must not silently accumulate large forecast exports.
        """
        self.assertEqual(self.initial_prediction_exports, [])
        self.assertEqual(list(self.root.rglob(".plot-predictions-*")), [])

    def test_completed_driver_resume_reuses_checkpoints_and_training_scales(self):
        """This test aims to verify that completed driver resume never launches training or refits scales.

        Test ID: WRUN20
        Given: A completed real three-model campaign with saved checkpoints and train-only scales.
        When: Resume with worker launches and normalization fitting deliberately failing if invoked.
        Expect: Resume succeeds while saved source, architecture, scale and checkpoint bytes are identical.
        Why: Generating fresh comparisons from completed runs must retain the original fitted models.
        """
        paths = [
            directory / name
            for _, directory, _ in self.runs
            for name in ("data.json", "architecture.json", "normalization.json")
        ]
        paths.extend(checkpoint for _, _, checkpoint in self.runs)
        before = {path: path.read_bytes() for path in paths}
        with (
            patch.object(
                runtime, "_launch", side_effect=AssertionError("unexpected worker")
            ) as launch,
            patch.object(
                run_data,
                "_fit_normalization",
                side_effect=AssertionError("unexpected refit"),
            ) as fit,
        ):
            output = train_well.run_dataset(
                self.path, resume=True, device="cpu", plot_count=0, gif_stride=2
            )
        self.assertEqual(output, self.output)
        launch.assert_not_called()
        fit.assert_not_called()
        self.assertEqual({path: path.read_bytes() for path in paths}, before)

    def test_resume_rejects_changed_training_plan_before_evaluating(self):
        """This test aims to verify that driver resume rejects a different saved training plan.

        Test ID: WRUN21
        Given: A completed one-epoch campaign and a declaration changing its training epochs to two.
        When: Resume that declaration while test-report evaluation deliberately fails if reached.
        Expect: The saved comparison plan mismatch raises before any report evaluation.
        Why: Reusing checkpoints under changed hyperparameters would misrepresent the trained experiment.
        """
        changed = json.loads(self.path.read_text())
        changed["training"]["epochs"] = 2
        path = self.root / "changed-plan.json"
        path.write_text(json.dumps(changed), encoding="utf-8")
        with patch.object(
            train_well,
            "evaluate_test",
            side_effect=AssertionError("unexpected evaluation"),
        ) as evaluate:
            with self.assertRaisesRegex(ValueError, "settings.*saved plan"):
                train_well.run_dataset(path, resume=True, device="cpu", plot_count=0)
        evaluate.assert_not_called()

    def test_comparison_rejects_report_with_different_test_identity(self):
        """This test aims to verify that combined comparison rejects a report for different test records.

        Test ID: WRUN22
        Given: Valid model reports and a copied FNO table whose first record ID is changed.
        When: Combine the reports against the original authoritative membership.
        Expect: ValueError identifies different ordered test records before any metrics are combined.
        Why: Compatible counts alone do not establish comparable scientific test populations.
        """
        with tempfile.TemporaryDirectory(
            prefix=".bad-report-", dir=self.case.path
        ) as temporary:
            root = Path(temporary)
            report = root / "bad-report"
            report.mkdir()
            (report / "metrics.json").write_bytes(
                (self.reports["FNO"] / "metrics.json").read_bytes()
            )
            with (self.reports["FNO"] / "per_trajectory.csv").open(newline="") as file:
                reader = csv.DictReader(file)
                columns, rows = reader.fieldnames, list(reader)
            rows[0]["record_id"] = "unrelated-native-record"
            with (report / "per_trajectory.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            reports = {**self.reports, "FNO": report}
            with self.assertRaisesRegex(ValueError, "ordered test records"):
                train_well.compare_reports(
                    self.runs,
                    reports,
                    self.case,
                    root / "output",
                    caches={},
                    plot_count=0,
                    gif_stride=2,
                )

    def test_prediction_cache_is_removed_after_report_failure(self):
        """This test aims to verify that temporary comparison caches are removed after evaluation failure.

        Test ID: WRUN23
        Given: An existing campaign and a report writer that creates a cache then deliberately fails.
        When: Invoke the driver while reusing the completed campaign path.
        Expect: The report error propagates and no .plot-predictions directory remains.
        Why: Failed comparisons must not leave large hidden full-trajectory caches behind.
        """

        def fail(settings, directory, **kwargs):
            cache = kwargs["plot_cache"]
            cache.mkdir(parents=True)
            np.save(cache / "partial.npy", np.ones((1, 2, 3, 2)), allow_pickle=False)
            raise RuntimeError("deliberate report failure")

        with (
            patch.object(train_well, "run_comparison", return_value=self.output.parent),
            patch.object(train_well, "evaluate_test", side_effect=fail),
        ):
            with self.assertRaisesRegex(RuntimeError, "deliberate report failure"):
                train_well.run_dataset(self.path, resume=True, device="cpu")
        self.assertEqual(list(self.root.rglob(".plot-predictions-*")), [])

    def test_individual_metric_figures_keep_the_architecture_label(self):
        """This test aims to verify that each model's metric figure uses its architecture label.

        Test ID: WRUN24
        Given: A real FNO, SNO and LSNO evaluation that also computes L1 and L2 summary columns.
        When: Observe the result keys supplied to each individual metric figure renderer.
        Expect: The three singleton figure labels are FNO, SNO and LSNO in model order.
        Why: Scalar metric names must not replace the trained model's name in saved figures.
        """
        individual = [labels for labels in self.metric_labels if len(labels) == 1]
        self.assertEqual(individual, [("FNO",), ("SNO",), ("LSNO",)])


class RadiativeWellDriverWorkflowTests(unittest.TestCase):
    def test_radiative_scalar_vector_task_trains_all_three_native_models(self):
        """This test aims to verify that the radiative scalar/vector selection trains every model.

        Test ID: WRUN25
        Given: Official two-record 2x3 TRL roles storing density, pressure and two velocity components.
        When: Run the real three-model CPU driver on reversed native spatial axes without a static field.
        Expect: All architectures predict four channels, report every two-step test forecast and preserve raw bytes.
        Why: Successful masked Helmholtz training alone cannot establish the radiative problem's independent workflow.
        """
        with tempfile.TemporaryDirectory(prefix="well-script-radiative-") as temporary:
            root = Path(temporary)
            dataset = "turbulent_radiative_layer_2D"
            for role, offset in (("train", 0), ("valid", 10000), ("test", 20000)):
                path = root / "raw" / "data" / role / "tiny.h5"
                write_well_fixture(path, dataset_name=dataset, offset=offset)
                with h5py.File(path, "r+") as handle:
                    fields = handle["t0_fields"]
                    density = fields["density"]
                    pressure = fields.create_dataset("pressure", data=density[...] + 5)
                    for name, value in density.attrs.items():
                        pressure.attrs[name] = value
                    fields.attrs["field_names"] = np.asarray(
                        ["density", "pressure"], dtype=h5py.string_dtype()
                    )
            original = raw_bytes(root)
            configuration = train_well.build_configuration(
                dataset,
                root / "raw",
                root / "runs",
                history=2,
                rollout_steps=1,
                epochs=1,
                batch_size=4,
                accelerator="cpu",
            )
            configuration["models"] = small_model_parameters()
            path = root / "radiative.json"
            path.write_text(json.dumps(configuration), encoding="utf-8")
            with patch.dict(
                os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            ):
                output = train_well.run_dataset(path, device="cpu", plot_count=0)
            runs = train_well.campaign_runs(load_comparison(path))
            summary = json.loads((output / "metrics.json").read_text())
            self.assertEqual(set(summary["models"]), {"FNO", "SNO", "LSNO"})
            self.assertEqual(summary["dataset"], dataset)
            self.assertEqual(summary["trajectories"], 2)
            self.assertEqual(summary["forecast_steps"], 2)
            expected_ids = None
            for settings, directory, checkpoint in runs:
                label = settings["model"]["model"].upper()
                with self.subTest(model=label):
                    self.assertTrue(checkpoint.is_file())
                    self.assertEqual(
                        json.loads((directory / "run.json").read_text())["status"],
                        "completed",
                    )
                    snapshot = json.loads((directory / "data.json").read_text())
                    self.assertEqual(snapshot["layout"]["shape"], [4, 2, 3, 4])
                    self.assertEqual(snapshot["layout"]["static_channels"], [])
                    self.assertEqual(
                        snapshot["task"]["fields"], ["density", "pressure", "velocity"]
                    )
                    self.assertEqual(
                        [
                            channel["field_name"]
                            for channel in snapshot["layout"]["channels"]
                        ],
                        ["density", "pressure", "velocity", "velocity"],
                    )
                    identities = [
                        record["record_id"] for record in snapshot["membership"]["test"]
                    ]
                    if expected_ids is None:
                        expected_ids = identities
                    self.assertEqual(identities, expected_ids)
                    parameters = settings["model"]["parameters"]
                    if label == "FNO":
                        self.assertEqual(parameters["in_channels"], 8)
                        self.assertEqual(parameters["out_channels"], 4)
                    else:
                        self.assertEqual(parameters["channels_per_frame"], 4)
                        self.assertEqual(parameters["history"], 2)
                        self.assertEqual(parameters["static_channels"], 0)
                        self.assertEqual(parameters["grid_size"], [2, 3])
                    report = directory / "evaluation"
                    metrics = json.loads((report / "metrics.json").read_text())
                    self.assertEqual(metrics["model"], label)
                    self.assertEqual(metrics["forecast_steps"], 2)
                    self.assertEqual(metrics["trajectories"], 2)
                    self.assertEqual(len(metrics["relative_l2_per_step_mean"]), 2)
                    self.assertTrue(np.isfinite(metrics["full_relative_l2_mean"]))
                    with (report / "per_trajectory.csv").open(newline="") as file:
                        rows = list(csv.DictReader(file))
                    self.assertEqual([row["record_id"] for row in rows], identities)
            self.assertEqual(len(expected_ids), 2)
            self.assertEqual(raw_bytes(root), original)


if __name__ == "__main__":
    unittest.main()
