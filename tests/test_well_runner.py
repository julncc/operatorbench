"""Exercise the actual FNO worker pipeline using tiny official Well files."""

from operatorbench.experiments import (
    comparisons,
    execution,
    run_data,
    run_models,
    runtime,
)

import json
import math
import os
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from operatorbench.data.case_data import load_source_case
from operatorbench.experiments.experiment_files import create_run

from test_experiment_source_files import settings_for
from test_training_sources import h5py, source_case
from test_trajectories import write_well_fixture


def write_config(root):
    """Declare a one-epoch scalar FNO run on a real rectangular Well fixture."""
    case = source_case(root, well=True)
    config = settings_for(case)
    config.update(
        {
            "model": {
                "model": "fno",
                "parameters": {
                    "in_channels": 1,
                    "out_channels": 1,
                    "hidden_channels": 2,
                    "n_modes": [2, 2],
                    "n_layers": 1,
                },
            },
            "training": {
                "loss": "mse",
                "normalization": "max_abs",
                "epochs": 1,
                "batch_size": 2,
                "scheduler_step": 1,
            },
            "pretraining": {"enabled": False},
            "execution": {
                "accelerator": "cpu",
                "devices": 1,
                "strategy": "auto",
                "workers": 0,
            },
        }
    )
    path = root / "experiment.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def raw_bytes(root):
    """Snapshot all raw file names and bytes independently of run metadata."""
    raw = root / "raw"
    return {
        str(path.relative_to(raw)): path.read_bytes()
        for path in raw.rglob("*")
        if path.is_file()
    }


@unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
class WellCompletedRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        environment = patch.dict(
            os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        )
        environment.start()
        cls.addClassCleanup(environment.stop)
        cls.path = write_config(cls.root)
        cls.before = raw_bytes(cls.root)
        cls.directory = execution.run_experiment(cls.path, 0)

    def test_actual_fit_and_test_save_checkpoint_and_finite_result(self):
        """This test aims to verify that run_experiment completes real Well FNO training.

        Test ID: WR01
        Given: Two trajectories per official role on a rectangular 2-by-3 grid.
        When: Run one CPU FNO epoch and its separate checkpoint test worker.
        Expect: A checkpoint, finite test relative error and completed status are saved.
        Why: Reader integration must reach real optimization and evaluation beyond mocked orchestration.
        """
        self.assertTrue((self.directory / "checkpoints" / "last.ckpt").is_file())
        result = json.loads((self.directory / "result.json").read_text())
        self.assertTrue(math.isfinite(result["test"]["test/relative_l2_full"]))
        self.assertEqual(
            json.loads((self.directory / "run.json").read_text())["status"], "completed"
        )

    def test_maxabs_uses_only_selected_training_frames(self):
        """This test aims to verify that the Well runner fits max-absolute scales on training only.

        Test ID: WR02
        Given: Training prefix maximum 1212 and validation/test values above 10000.
        When: Inspect the statistics from the completed run.
        Expect: Scale is exactly 1212 and provenance contains the exact saved train membership.
        Why: Held-out values and unselected later frames must not influence normalization.
        """
        statistics = json.loads((self.directory / "normalization.json").read_text())
        snapshot = json.loads((self.directory / "data.json").read_text())
        self.assertEqual(statistics["scale"], [1212.0])
        self.assertEqual(statistics["training"], snapshot["membership"]["train"])
        self.assertEqual(snapshot["layout"]["shape"], [3, 2, 3, 1])

    def test_complete_pipeline_does_not_write_raw_collection(self):
        """This test aims to verify that Well training leaves its raw collection untouched.

        Test ID: WR03
        Given: Exact raw file names and bytes captured before launching the run.
        When: Compare the collection after real fit and test workers complete.
        Expect: Every raw file and byte is unchanged and output is under the separate artifact root.
        Why: Normalization, checkpoints and experiment metadata must not alter external data.
        """
        self.assertEqual(raw_bytes(self.root), self.before)
        self.assertEqual(self.directory.parent.parent, self.root / "artifacts")


@unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
class WellResumeRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        environment = patch.dict(
            os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        )
        environment.start()
        self.addCleanup(environment.stop)
        self.path = write_config(self.root)
        self.directory = self.root / "artifacts" / "runs" / "source-run"

    def test_resume_uses_saved_normalization_without_refitting(self):
        """This test aims to verify that Well resume reuses saved normalization and membership.

        Test ID: WR04
        Given: A real FNO checkpoint from a run deliberately interrupted before test evaluation.
        When: Resume while normalization fitting deliberately raises if invoked.
        Expect: Evaluation completes and data.json and normalization.json remain byte-identical.
        Why: Resumed workers must use the original training scale and official assignment.
        """
        launch = execution._launch

        def interrupt_test(directory, stage, **options):
            if stage == "test":
                raise RuntimeError("intentional test interruption")
            return launch(directory, stage, **options)

        with patch.object(execution, "_launch", side_effect=interrupt_test):
            with self.assertRaisesRegex(RuntimeError, "intentional test interruption"):
                execution.run_experiment(self.path, 0)
        names = ("data.json", "normalization.json")
        before = {name: (self.directory / name).read_bytes() for name in names}
        with patch.object(
            execution,
            "_fit_normalization",
            side_effect=AssertionError("unexpected refit"),
        ):
            resumed = execution.run_experiment(self.path, 0, resume=True)
        self.assertEqual(resumed, self.directory)
        self.assertTrue((resumed / "result.json").is_file())
        self.assertEqual(
            {name: (resumed / name).read_bytes() for name in names}, before
        )

    def test_changed_official_membership_fails_before_worker_launch(self):
        """This test aims to verify that Well resume rejects a changed official collection.

        Test ID: WR05
        Given: A saved run followed by an additional train HDF5 shard.
        When: Resume with worker launch replaced by a captured mock.
        Expect: A membership mismatch raises and no training or evaluation worker launches.
        Why: Resuming must not silently incorporate newly downloaded trajectories.
        """
        with patch.object(
            execution, "_execute", side_effect=RuntimeError("intentional stop")
        ):
            with self.assertRaisesRegex(RuntimeError, "intentional stop"):
                execution.run_experiment(self.path, 0)
        write_well_fixture(
            self.root / "raw" / "data" / "train" / "extra.h5",
            dataset_name="turbulent_radiative_layer_2D",
            offset=30000,
        )
        with patch.object(execution, "_launch") as launch:
            with self.assertRaisesRegex(ValueError, "membership"):
                execution.run_experiment(self.path, 0, resume=True)
        launch.assert_not_called()

    def test_plot_prediction_rejects_another_forecast_task_without_normalization(self):
        """This test aims to verify that plotting rejects data from another forecast task.

        Test ID: WR06
        Given: A saved Well run without normalization and a case using a different history length.
        When: Request its plotting model while model construction and weight loading deliberately fail if called.
        Expect: The saved-data mismatch is reported before either model or checkpoint access.
        Why: Comparisons must enforce the complete saved declaration even when no scale provenance exists.
        """
        case = source_case(self.root / "comparison", well=True)
        settings = settings_for(case)
        directory = create_run(
            settings,
            architecture={"model": "fno"},
            data_snapshot=case.snapshot,
        )
        (directory / "checkpoints").mkdir()
        (directory / "checkpoints" / "last.ckpt").touch()
        other_spec = replace(case.spec, task=replace(case.spec.task, history=2))
        other_case = load_source_case(other_spec, 0)
        with (
            patch.object(
                run_models, "_model", side_effect=AssertionError("unexpected model")
            ) as model,
            patch.object(
                run_models.torch,
                "load",
                side_effect=AssertionError("unexpected weights"),
            ) as load,
        ):
            with self.assertRaisesRegex(ValueError, "prediction data does not match"):
                run_models._prediction_model(
                    settings, other_case, directory, device="cpu"
                )
        model.assert_not_called()
        load.assert_not_called()


@unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
class WellComparisonRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        environment = patch.dict(
            os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        )
        environment.start()
        cls.addClassCleanup(environment.stop)
        cls.path = write_config(cls.root)
        config = json.loads(cls.path.read_text())
        model = config.pop("model")
        config["models"] = {model["model"]: model["parameters"]}
        config["visualization"] = {"trajectories_per_role": 1}
        cls.path.write_text(json.dumps(config), encoding="utf-8")
        cls.output = comparisons.run_comparison(cls.path, 0)
        cls.directory = cls.root / "artifacts" / "runs" / "source-run-fno-fold-0"

    def test_lazy_campaign_plots_preserve_official_record_identities(self):
        """This test aims to verify that a real Well comparison plots its official role records.

        Test ID: WR07
        Given: A tiny rectangular Well collection and a one-epoch CPU FNO campaign.
        When: Complete training, lazy train/validation inspection and test comparison plotting.
        Expect: Fold zero stays official and every saved image identifies the expected native record.
        Why: Campaign orchestration must connect lazy source access to images without changing membership.
        """
        snapshot = json.loads((self.directory / "data.json").read_text())
        self.assertEqual(snapshot["fold"], 0)
        self.assertEqual(snapshot["split"], {"policy": "official"})
        inspection = json.loads(
            (self.directory / "plots" / "predictions" / "inspection.json").read_text()
        )
        comparison = json.loads(
            (self.output / "fold-0" / "comparison.json").read_text()
        )
        for role, native in (("train", "train"), ("val", "valid"), ("test", "test")):
            with self.subTest(role=role):
                expected_id = "the_well:" + json.dumps(
                    [
                        "tiny-release",
                        "turbulent_radiative_layer_2D",
                        f"data/{native}/tiny.h5",
                        0,
                    ],
                    separators=(",", ":"),
                )
                identity = (
                    comparison["test_record"]
                    if role == "test"
                    else inspection["records"][role][0]
                )
                self.assertEqual(identity["record_id"], expected_id)
                self.assertEqual(identity["group_id"], expected_id)
                self.assertEqual(
                    snapshot["membership"][role][0]["record_id"], expected_id
                )
                if role == "test":
                    image = self.output / "fold-0" / "channel-000.png"
                else:
                    image = (
                        self.directory
                        / "plots"
                        / "predictions"
                        / role
                        / "trajectory-000-channel-000.png"
                    )
                self.assertTrue(image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_completed_lazy_campaign_resume_reuses_model_and_scales(self):
        """This test aims to verify that completed Well comparisons resume without fitting.

        Test ID: WR08
        Given: A completed Well FNO campaign with saved scales, membership and model checkpoint.
        When: Resume while worker launch and normalization fitting deliberately raise if invoked.
        Expect: Saved model plots are reused or regenerated and snapshot/statistic bytes stay unchanged.
        Why: Completed campaigns must retain their original normalization and official assignment.
        """
        names = ("data.json", "normalization.json")
        before = {name: (self.directory / name).read_bytes() for name in names}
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
            output = comparisons.run_comparison(self.path, 0, resume=True)
        self.assertEqual(output, self.output)
        launch.assert_not_called()
        fit.assert_not_called()
        self.assertEqual(
            {name: (self.directory / name).read_bytes() for name in names}, before
        )
        self.assertTrue((output / "fold-0" / "channel-000.png").is_file())


if __name__ == "__main__":
    unittest.main()
