"""Protect native inputs from aliased report, prediction and aggregate outputs."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from operatorbench.data.case_data import load_source_case
from operatorbench.experiments import inspection
from operatorbench.experiments.experiment_config import load_experiment
from operatorbench.inference.physical_reports import write_physics_arrays
from operatorbench.inference.seed_reports import aggregate_seed_reports
from operatorbench.utils import atomic_output, checked_output_path, check_output_tree
from operatorbench.visualization.evaluation_plots import save_evaluation_gif
from operatorbench.visualization.experiment_plots import save_figure

from test_seed_reports import report_fixture
from test_train_well_script import train_well
from test_training_sources import source_case
from test_well_baseline import baseline_spec
from test_well_runner import write_config

DATASETS = ("turbulent_radiative_layer_2D", "helmholtz_staircase")


def tree_snapshot(root):
    """Capture entry names, link destinations and exact ordinary-file contents."""
    result = {}
    for path in sorted(root.rglob("*")):
        name = str(path.relative_to(root))
        if path.is_symlink():
            result[name] = ("symlink", os.readlink(path))
        elif path.is_dir():
            result[name] = ("directory",)
        elif path.is_file():
            result[name] = ("file", path.read_bytes())
        else:
            result[name] = ("other", stat.S_IFMT(path.lstat().st_mode))
    return result


def report_run(root, dataset):
    """Build native role files and a saved run without constructing any model."""
    case = (
        source_case(root, well=True)
        if dataset == DATASETS[0]
        else load_source_case(baseline_spec(root), 0)
    )
    directory = case.path / "runs" / "fno"
    directory.mkdir(parents=True)
    (directory / "data.json").write_text(json.dumps(case.snapshot), encoding="utf-8")
    checkpoint = directory / "checkpoints" / "best-epoch=0.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    settings = {
        "data": {
            "workers": 1,
            "cases": [
                {
                    "name": case.name,
                    "artifact_path": str(case.path),
                    "source": case.snapshot["source"],
                    "split": case.snapshot["split"],
                    "task": case.snapshot["task"],
                    "folds": [0],
                }
            ],
        },
        "model": {"model": "fno", "parameters": {}},
        "training": {"normalization": "none"},
        "run": {
            "name": "fno",
            "seed": 17,
            "case": case.name,
            "fold": 0,
            "test_checkpoint": "best",
        },
    }
    return case, settings, directory, checkpoint


@contextmanager
def declared_forecast(checkpoint):
    """Replace weights and inference only; retain native reads and report writers."""

    def forecast(model, device, values, history, **options):
        return np.asarray(
            values[history:].numpy() * np.float32(1.125), dtype=np.float32
        )

    with (
        patch.object(train_well, "_checkpoint", return_value=checkpoint),
        patch.object(train_well, "build_model", return_value=object()),
        patch.object(
            train_well, "restore_prediction_model", return_value=(object(), None)
        ),
        patch.object(train_well, "predict_trajectory", side_effect=forecast) as predict,
    ):
        yield predict


class OutputPathContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="report-path-contract-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "output"
        self.output.mkdir()
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.marker = self.raw / "original.bin"
        self.marker.write_bytes(b"unchanged source bytes")

    def test_path_rejects_live_and_dangling_symlink_components(self):
        """This test aims to verify that checked_output_path rejects every symlink component.

        Test ID: ROUT01
        Given: Live and dangling output-directory aliases leading to external paths.
        When: Validate an uncreated report below either linked component.
        Expect: ValueError and unchanged raw and external directory membership.
        Why: Resolving a destination first can conceal an alias that redirects later writes.
        """
        for name, target in (("live", self.raw), ("dangling", self.root / "missing")):
            alias = self.output / name
            alias.symlink_to(target, target_is_directory=True)
            before = tree_snapshot(self.root)
            with self.subTest(alias=name), self.assertRaises(ValueError):
                checked_output_path(alias / "nested" / "metrics.json", root=self.output)
            self.assertEqual(tree_snapshot(self.root), before)

    def test_path_rejects_hardlinked_output_file(self):
        """This test aims to verify that checked_output_path rejects multiply linked output files.

        Test ID: ROUT02
        Given: A report filename hardlinked to an original source file.
        When: Validate that output leaf under its otherwise ordinary output directory.
        Expect: ValueError before either hardlink's bytes change.
        Why: A hardlink has no symlink target but ordinary writes can still overwrite raw data.
        """
        destination = self.output / "metrics.json"
        os.link(self.marker, destination)
        before = tree_snapshot(self.root)
        with self.assertRaises(ValueError):
            checked_output_path(destination, root=self.output)
        self.assertEqual(tree_snapshot(self.root), before)

    def test_path_rejects_destination_outside_declared_root(self):
        """This test aims to verify that checked_output_path enforces its explicit output root.

        Test ID: ROUT03
        Given: An ordinary new filename in a sibling directory, without aliases.
        When: Validate it against the designated output root.
        Expect: ValueError and no sibling output directory is created.
        Why: Protecting source aliases alone does not confine artifacts to the requested output folder.
        """
        outside = self.root / "other" / "metrics.json"
        with self.assertRaises(ValueError):
            checked_output_path(outside, root=self.output)
        self.assertFalse(outside.parent.exists())

    def test_path_rejects_overlap_with_explicit_raw_collection(self):
        """This test aims to verify that checked_output_path excludes declared raw collections.

        Test ID: ROUT04
        Given: An otherwise contained output path below a forbidden native collection.
        When: Validate it with the common ancestor as root and the raw directory forbidden.
        Expect: ValueError before the raw directory gains any entry.
        Why: Output-root containment must not authorize writes to data nested within that root.
        """
        before = tree_snapshot(self.raw)
        with self.assertRaises(ValueError):
            checked_output_path(
                self.raw / "report.json", root=self.root, forbidden=(self.raw,)
            )
        self.assertEqual(tree_snapshot(self.raw), before)

    def test_recursive_preflight_rejects_deep_linked_leaf(self):
        """This test aims to verify that check_output_tree inspects existing nested report leaves.

        Test ID: ROUT05
        Given: A normal output tree with a linked image several directories below it.
        When: Validate the whole tree before any report writer runs.
        Expect: ValueError despite the root and intermediate directories being ordinary.
        Why: Checking only the output directory misses aliases in later generated filenames.
        """
        leaf = self.output / "plots" / "nested" / "image.png"
        leaf.parent.mkdir(parents=True)
        leaf.symlink_to(self.marker)
        before = tree_snapshot(self.root)
        with self.assertRaises(ValueError):
            check_output_tree(self.output, root=self.output)
        self.assertEqual(tree_snapshot(self.root), before)

    def test_recursive_preflight_rejects_nonregular_output_entry(self):
        """This test aims to verify that check_output_tree rejects a FIFO rather than opening it.

        Test ID: ROUT06
        Given: A named pipe among otherwise ordinary report entries.
        When: Preflight the output tree.
        Expect: ValueError without reading the pipe or changing any entry.
        Why: Nonregular paths can block publication or redirect effects beyond an ordinary artifact file.
        """
        os.mkfifo(self.output / "unexpected-pipe")
        before = tree_snapshot(self.root)
        with self.assertRaises(ValueError):
            check_output_tree(self.output, root=self.output)
        self.assertEqual(tree_snapshot(self.root), before)

    def test_failed_atomic_writer_preserves_previous_artifact_and_removes_temporary(
        self,
    ):
        """This test aims to verify that atomic_output preserves its destination on writer failure.

        Test ID: ROUT20
        Given: An existing ordinary report and a writer that fails after writing partial temporary bytes.
        When: Exit atomic publication through that deliberately raised RuntimeError.
        Expect: The original report and every other entry stay identical, with no temporary file remaining.
        Why: A failed renderer or array serializer must not leave a truncated artifact or stray output.
        """
        destination = self.output / "metrics.json"
        destination.write_bytes(b"previous complete report")
        before = tree_snapshot(self.root)
        with self.assertRaisesRegex(RuntimeError, "intentional writer failure"):
            with atomic_output(destination, root=self.output) as temporary:
                self.assertEqual(temporary.parent, self.output)
                temporary.write_bytes(b"incomplete replacement")
                raise RuntimeError("intentional writer failure")
        self.assertEqual(tree_snapshot(self.root), before)

    def test_failed_atomic_replacement_preserves_previous_artifact_and_cleans_temporary(
        self,
    ):
        """This test aims to verify that atomic_output cleans up a failed publication operation.

        Test ID: ROUT21
        Given: An existing report and a complete new temporary file, but os.replace deliberately fails.
        When: Publish through atomic_output while the replacement raises OSError.
        Expect: The error propagates, the prior report stays intact and no temporary entry survives.
        Why: Filesystem publication failures must not destroy the last complete artifact.
        """
        destination = self.output / "metrics.json"
        destination.write_bytes(b"previous complete report")
        before = tree_snapshot(self.root)
        with patch(
            "operatorbench.utils.os.replace",
            side_effect=OSError("intentional replacement failure"),
        ):
            with self.assertRaisesRegex(OSError, "intentional replacement failure"):
                with atomic_output(destination, root=self.output) as temporary:
                    temporary.write_bytes(b"complete replacement")
        self.assertEqual(tree_snapshot(self.root), before)

    def test_successful_atomic_publication_keeps_temporary_and_artifact_inside_output(
        self,
    ):
        """This test aims to verify that atomic_output publishes complete bytes within its output root.

        Test ID: ROUT22
        Given: An existing ordinary report and a complete replacement payload.
        When: Successfully finish its atomic publication context.
        Expect: Only the destination changes, with all temporary storage inside its output parent.
        Why: Failure protection must retain normal replacement behavior without external temporary artifacts.
        """
        destination = self.output / "metrics.json"
        destination.write_bytes(b"previous complete report")
        raw_before = tree_snapshot(self.raw)
        with atomic_output(destination, root=self.output) as temporary:
            self.assertEqual(temporary.parent, self.output)
            self.assertEqual(temporary.suffix, ".json")
            self.assertEqual(destination.read_bytes(), b"previous complete report")
            temporary.write_bytes(b"complete replacement")
        self.assertEqual(destination.read_bytes(), b"complete replacement")
        self.assertEqual(
            {path.name for path in self.output.iterdir()}, {"metrics.json"}
        )
        self.assertEqual(tree_snapshot(self.raw), raw_before)


class NativeReportOutputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="native-report-protection-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def assert_report_refused(self, root, settings, directory, checkpoint, **options):
        """Require complete preflight before prediction or filesystem mutation."""
        before = tree_snapshot(root)
        with declared_forecast(checkpoint) as predict:
            with self.assertRaises(ValueError):
                train_well.evaluate_test(settings, directory, device="cpu", **options)
        predict.assert_not_called()
        self.assertEqual(tree_snapshot(root), before)

    def test_plotting_raw_collection_without_run_config_does_not_create_a_lock(self):
        """This test aims to verify that plot_saved_run rejects raw collections before locking.

        Test ID: ROUT24
        Given: Each native collection with official role files but no saved-run config.json.
        When: Supply its raw directory to the saved-run plotting entry point.
        Expect: FileNotFoundError and identical source bytes and directory membership, without .runner.lock.
        Why: A mistaken plotting path must not create an experiment lock among downloaded data.
        """
        for dataset in DATASETS:
            root = self.root / dataset
            report_run(root, dataset)
            raw = root / "raw"
            before = tree_snapshot(root)
            with self.subTest(dataset=dataset):
                with self.assertRaises(FileNotFoundError):
                    inspection.plot_saved_run(raw, trajectories_per_role=1)
                self.assertEqual(tree_snapshot(root), before)
                self.assertFalse((raw / ".runner.lock").exists())

    def test_loading_config_rejects_declared_artifact_directory_alias(self):
        """This test aims to verify that load_experiment checks the declared artifact path for aliases.

        Test ID: ROUT25
        Given: A valid native experiment whose artifact_path links to an unrelated ordinary directory.
        When: Parse the configuration through the public experiment loader.
        Expect: ValueError with every source, configuration and destination entry unchanged.
        Why: Resolving configuration paths first must not conceal a redirected output root.
        """
        path = write_config(self.root)
        outside = self.root / "unrelated-output"
        outside.mkdir()
        (outside / "original.bin").write_bytes(b"unrelated original bytes")
        alias = self.root / "artifact-alias"
        alias.symlink_to(outside, target_is_directory=True)
        config = json.loads(path.read_text())
        config["data"]["cases"][0]["artifact_path"] = str(alias)
        path.write_text(json.dumps(config), encoding="utf-8")
        before = tree_snapshot(self.root)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            load_experiment(path)
        self.assertEqual(tree_snapshot(self.root), before)

    def test_loading_config_rejects_artifact_alias_hidden_before_parent_traversal(self):
        """This test aims to verify that load_experiment rejects an alias preceding a parent traversal.

        Test ID: ROUT26
        Given: A native configuration declaring artifacts/alias/../escaped-output, with alias targeting elsewhere.
        When: Parse the configuration before any case preparation or output publication.
        Expect: ValueError and unchanged raw, artifact and external directory contents.
        Why: Lexically collapsing parent components can hide the alias that changes the actual output location.
        """
        path = write_config(self.root)
        output = self.root / "artifacts"
        output.mkdir(exist_ok=True)
        outside = self.root / "unrelated-output"
        target = outside / "child"
        target.mkdir(parents=True)
        (outside / "original.bin").write_bytes(b"unrelated original bytes")
        alias = output / "alias"
        alias.symlink_to(target, target_is_directory=True)
        config = json.loads(path.read_text())
        config["data"]["cases"][0]["artifact_path"] = str(
            alias / ".." / "escaped-output"
        )
        path.write_text(json.dumps(config), encoding="utf-8")
        before = tree_snapshot(self.root)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            load_experiment(path)
        self.assertEqual(tree_snapshot(self.root), before)

    def test_prediction_file_symlink_cannot_overwrite_native_hdf5(self):
        """This test aims to verify that evaluate_test refuses aliased prediction filenames.

        Test ID: ROUT07
        Given: Each native problem and a saved prediction filename linked to its raw HDF5 shard.
        When: Request complete-test evaluation with prediction persistence enabled.
        Expect: Rejection before inference, with exact source bytes and all entry names unchanged.
        Why: np.save follows file aliases and can replace a downloaded trajectory with forecast bytes.
        """
        for dataset in DATASETS:
            root = self.root / dataset
            _, settings, directory, checkpoint = report_run(root, dataset)
            destination = (
                directory / "evaluation" / "predictions" / "trajectory-0000.npy"
            )
            destination.parent.mkdir(parents=True)
            destination.symlink_to(next((root / "raw").rglob("*.h5")))
            with self.subTest(dataset=dataset):
                self.assert_report_refused(
                    root,
                    settings,
                    directory,
                    checkpoint,
                    plot_count=0,
                    save_predictions=True,
                )

    def test_prediction_directory_alias_cannot_publish_into_raw_or_external_folder(
        self,
    ):
        """This test aims to verify that evaluate_test refuses redirected prediction directories.

        Test ID: ROUT08
        Given: Native cases whose prediction directory links to raw data or an external folder.
        When: Request prediction persistence for every official test trajectory.
        Expect: Rejection before inference and no new files or directories at either linked destination.
        Why: A safe prediction basename does not protect a directory alias above it.
        """
        for dataset in DATASETS:
            for target_name in ("raw", "outside"):
                root = self.root / dataset / target_name
                _, settings, directory, checkpoint = report_run(root, dataset)
                target = root / target_name
                target.mkdir(exist_ok=True)
                output = directory / "evaluation"
                output.mkdir()
                (output / "predictions").symlink_to(target, target_is_directory=True)
                with self.subTest(dataset=dataset, target=target_name):
                    self.assert_report_refused(
                        root,
                        settings,
                        directory,
                        checkpoint,
                        plot_count=0,
                        save_predictions=True,
                    )

    def test_hardlinked_metric_leaves_cannot_overwrite_native_hdf5(self):
        """This test aims to verify that evaluate_test refuses hardlinked JSON, CSV and error arrays.

        Test ID: ROUT09
        Given: Both native problems with one report leaf hardlinked to a raw HDF5 shard.
        When: Evaluate with metrics.json, metrics.csv or per_trajectory_step_errors.npy aliased.
        Expect: Each case fails before inference, preserving exact raw and output directory contents.
        Why: Directory and symlink checks do not detect ordinary filenames sharing a raw file's inode.
        """
        for dataset in DATASETS:
            for name in (
                "metrics.json",
                "metrics.csv",
                "per_trajectory_step_errors.npy",
            ):
                root = self.root / dataset / name
                _, settings, directory, checkpoint = report_run(root, dataset)
                output = directory / "evaluation"
                output.mkdir()
                os.link(next((root / "raw").rglob("*.h5")), output / name)
                with self.subTest(dataset=dataset, leaf=name):
                    self.assert_report_refused(
                        root, settings, directory, checkpoint, plot_count=0
                    )

    def test_field_plot_and_gif_directory_alias_is_rejected_before_inference(self):
        """This test aims to verify that evaluate_test rejects aliased field-image output directories.

        Test ID: ROUT10
        Given: Plot/GIF output directories linked to raw or external folders for both native problems.
        When: Request one genuine field example per model.
        Expect: Preflight rejects every alias without forecasting or adding any image or animation.
        Why: All visualization formats must remain under the declared output boundary.
        """
        for dataset in DATASETS:
            for target_name in ("raw", "outside"):
                root = self.root / dataset / target_name
                _, settings, directory, checkpoint = report_run(root, dataset)
                target = root / target_name
                target.mkdir(exist_ok=True)
                output = directory / "evaluation"
                output.mkdir()
                (output / "plots").symlink_to(target, target_is_directory=True)
                with self.subTest(dataset=dataset, target=target_name):
                    self.assert_report_refused(
                        root,
                        settings,
                        directory,
                        checkpoint,
                        plot_count=1,
                        gif_stride=1,
                    )

    def test_plot_cache_outside_artifact_root_is_rejected_before_inference(self):
        """This test aims to verify that evaluate_test confines optional prediction caches.

        Test ID: ROUT11
        Given: Native cases with a caller-supplied plot_cache outside their artifact roots.
        When: Request a field example using that otherwise ordinary cache path.
        Expect: Rejection before prediction and no cache or report directory publication.
        Why: Temporary comparison storage is still an artifact and must respect the output boundary.
        """
        for dataset in DATASETS:
            root = self.root / dataset
            _, settings, directory, checkpoint = report_run(root, dataset)
            with self.subTest(dataset=dataset):
                self.assert_report_refused(
                    root,
                    settings,
                    directory,
                    checkpoint,
                    plot_count=1,
                    plot_cache=root / "external-cache",
                )

    def test_normal_report_rerun_keeps_real_metrics_plots_gifs_and_caches_inside_output(
        self,
    ):
        """This test aims to verify that safe native report reruns still publish all requested artifacts.

        Test ID: ROUT12
        Given: Ordinary artifact directories for both native datasets and deterministic physical forecasts.
        When: Evaluate twice with real metric writers, field plots, GIFs, predictions and an in-root cache.
        Expect: Valid images/arrays inside artifacts, complete test coverage and byte-identical raw trees.
        Why: Alias protection must preserve supported reruns instead of disabling normal experiment outputs.
        """
        for dataset in DATASETS:
            root = self.root / dataset
            case, settings, directory, checkpoint = report_run(root, dataset)
            raw_before = tree_snapshot(root / "raw")
            cache = case.path / "comparison-cache"
            for _ in range(2):
                with declared_forecast(checkpoint):
                    output = train_well.evaluate_test(
                        settings,
                        directory,
                        device="cpu",
                        plot_count=1,
                        gif_stride=1,
                        save_predictions=True,
                        plot_cache=cache,
                    )
            with self.subTest(dataset=dataset):
                self.assertEqual(tree_snapshot(root / "raw"), raw_before)
                summary = json.loads((output / "metrics.json").read_text())
                self.assertEqual(summary["trajectories"], case.role_count("test"))
                self.assertEqual(
                    (output / "metrics.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n"
                )
                plot = output / "plots" / "trajectory-0000-channel-000"
                self.assertEqual(
                    plot.with_suffix(".png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n"
                )
                self.assertIn(
                    plot.with_suffix(".gif").read_bytes()[:6], (b"GIF87a", b"GIF89a")
                )
                self.assertEqual(
                    len(list((output / "predictions").glob("*.npy"))),
                    case.role_count("test"),
                )
                values = np.load(cache / "trajectory-0000.npy", allow_pickle=False)
                self.assertEqual(values.dtype, np.float32)
                self.assertEqual(values.shape[0], case.layout.shape[0] - case.history)
                self.assertTrue(
                    all(
                        path.resolve().is_relative_to(case.path)
                        for path in output.rglob("*")
                        if path.is_file()
                    )
                )


class AggregateOutputProtectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="aggregate-report-protection-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reports = report_fixture(self.root)
        self.output = self.root / "aggregate"
        self.output.mkdir()

    def test_seed_aggregation_rejects_symlinked_report_leaf_without_partial_publication(
        self,
    ):
        """This test aims to verify that seed aggregation rejects aliased report files before writes.

        Test ID: ROUT13
        Given: Real saved two-seed reports and aggregate metrics.json linked to a native source shard.
        When: Aggregate the selected model reports without training or inference.
        Expect: ValueError and every input, raw file and output entry remains unchanged.
        Why: Protecting per-model evaluation does not automatically protect the final campaign artifacts.
        """
        (self.output / "metrics.json").symlink_to(
            next((self.root / "raw").rglob("*.h5"))
        )
        before = tree_snapshot(self.root)
        with self.assertRaises(ValueError):
            aggregate_seed_reports(self.reports, self.output)
        self.assertEqual(tree_snapshot(self.root), before)

    def test_seed_aggregation_rejects_hardlinked_rollout_array_without_partial_publication(
        self,
    ):
        """This test aims to verify that seed aggregation rejects a hardlinked numerical output.

        Test ID: ROUT14
        Given: Real seed reports and an aggregate FNO error-array filename sharing a raw shard's inode.
        When: Request the complete seed comparison.
        Expect: ValueError before scalar tables, curves or arrays can mutate source bytes or add files.
        Why: Aggregate NumPy output needs the same hardlink protection as JSON and visualization output.
        """
        os.link(
            next((self.root / "raw").rglob("*.h5")),
            self.output / "fno-per_trajectory_step_errors_mean.npy",
        )
        before = tree_snapshot(self.root)
        with self.assertRaises(ValueError):
            aggregate_seed_reports(self.reports, self.output)
        self.assertEqual(tree_snapshot(self.root), before)


class DirectWriterProtectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="direct-writer-protection-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "output"
        self.output.mkdir()
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.marker = self.raw / "original.bin"
        self.marker.write_bytes(b"original source bytes")

    def assert_png_refused(self, path):
        """Exercise the real PNG publisher while retaining figure ownership on errors."""
        figure, axis = plt.subplots()
        axis.plot([0, 1], [1, 2])
        before = tree_snapshot(self.root)
        try:
            with self.assertRaises(ValueError):
                save_figure(figure, path)
        finally:
            plt.close(figure)
        self.assertEqual(tree_snapshot(self.root), before)

    def assert_gif_refused(self, path):
        """Exercise the real GIF publisher with a deterministic two-frame field."""
        reference = np.stack((np.ones((2, 3)), np.full((2, 3), 2.0)))
        before = tree_snapshot(self.root)
        try:
            with self.assertRaises(ValueError):
                save_evaluation_gif(
                    reference,
                    {"FNO": 1.125 * reference},
                    np.array([0.5, 1.0]),
                    path,
                    history=1,
                    stride=1,
                )
        finally:
            plt.close("all")
        self.assertEqual(tree_snapshot(self.root), before)

    def test_png_writer_rejects_symlinked_filename(self):
        """This test aims to verify that save_figure rejects an existing linked PNG leaf.

        Test ID: ROUT15
        Given: A PNG filename linked to an original source file.
        When: Call the actual figure publisher directly, without the experiment driver.
        Expect: ValueError while both the link and every original byte remain unchanged.
        Why: Shared visualization APIs must uphold output protection independently of caller preflight.
        """
        path = self.output / "figure.png"
        path.symlink_to(self.marker)
        self.assert_png_refused(path)

    def test_png_writer_rejects_linked_parent_directory(self):
        """This test aims to verify that save_figure rejects a directory alias above its PNG.

        Test ID: ROUT16
        Given: An output subdirectory linked to the raw collection.
        When: Publish a new PNG through that directory using the real writer.
        Expect: ValueError before creating the PNG or a temporary image under raw data.
        Why: Atomic leaf replacement alone does not prevent writes through an aliased parent.
        """
        parent = self.output / "plots"
        parent.symlink_to(self.raw, target_is_directory=True)
        self.assert_png_refused(parent / "figure.png")

    def test_gif_writer_rejects_symlinked_filename(self):
        """This test aims to verify that save_evaluation_gif rejects an existing linked GIF leaf.

        Test ID: ROUT17
        Given: A GIF filename linked to an original source file.
        When: Invoke the actual animation publisher with two valid forecast frames.
        Expect: ValueError with the source tree and link unchanged.
        Why: Animation publication must honor the same file-ownership boundary as static figures.
        """
        path = self.output / "forecast.gif"
        path.symlink_to(self.marker)
        self.assert_gif_refused(path)

    def test_gif_writer_rejects_linked_parent_directory(self):
        """This test aims to verify that save_evaluation_gif rejects an aliased animation directory.

        Test ID: ROUT18
        Given: A GIF output directory linked to the raw collection.
        When: Invoke the real animation writer through that directory.
        Expect: ValueError before either an animation or a temporary GIF is written in raw data.
        Why: Safe animation basenames cannot compensate for an unsafe output parent.
        """
        parent = self.output / "gifs"
        parent.symlink_to(self.raw, target_is_directory=True)
        self.assert_gif_refused(parent / "forecast.gif")

    def test_physical_array_writer_rejects_hardlinked_npz(self):
        """This test aims to verify that write_physics_arrays rejects a hardlinked archive leaf.

        Test ID: ROUT19
        Given: The physical_metrics.npz destination shares an original source file's inode.
        When: Publish a valid float64 prediction/reference/error archive directly.
        Expect: ValueError before changing source bytes or replacing the aliased output entry.
        Why: Dedicated physical diagnostics must protect inputs independently of the main report path.
        """
        os.link(self.marker, self.output / "physical_metrics.npz")
        before = tree_snapshot(self.root)
        with self.assertRaises(ValueError):
            write_physics_arrays(
                self.output, {"mass": np.ones((3, 1, 2), dtype=np.float64)}
            )
        self.assertEqual(tree_snapshot(self.root), before)

    def test_image_writers_reject_hardlinked_png_and_gif_leaves(self):
        """This test aims to verify that direct image writers reject multiply linked destinations.

        Test ID: ROUT23
        Given: PNG and GIF output leaves hardlinked to an original source file.
        When: Invoke each real publisher directly with valid figures or forecast fields.
        Expect: ValueError while source bytes, aliases and directory membership remain unchanged.
        Why: A direct renderer must enforce file ownership even without any symlink or driver preflight.
        """
        for suffix, publish in (
            (".png", self.assert_png_refused),
            (".gif", self.assert_gif_refused),
        ):
            path = self.output / f"forecast{suffix}"
            os.link(self.marker, path)
            with self.subTest(format=suffix):
                publish(path)


if __name__ == "__main__":
    unittest.main()
