"""Run the complete CLI with real operators and default physical diagnostics."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from operatorbench.experiments.experiment_config import load_comparison

from test_train_well_script import SCRIPT, small_model_parameters, train_well
from test_trajectories import write_well_fixture
from test_well_baseline import write_helmholtz


class WellFullPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="well-full-pipeline-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.data = cls.root / "datasets"
        cls.output = cls.root / "results"
        cls.datasets = ("turbulent_radiative_layer_2D", "helmholtz_staircase")
        for role, offset in (("train", 0), ("valid", 100), ("test", 1000)):
            helmholtz = cls.data / cls.datasets[1] / "data" / role / "tiny.h5"
            write_helmholtz(helmholtz, offset)
            with h5py.File(helmholtz, "r+") as handle:
                scalars = handle["scalars"]
                scalars.attrs["field_names"] = ["omega"]
                omega = scalars.create_dataset("omega", data=0.5)
                omega.attrs.update(sample_varying=False, time_varying=False)
            radiative = cls.data / cls.datasets[0] / "data" / role / "tiny.h5"
            write_well_fixture(radiative, dataset_name=cls.datasets[0], offset=offset)
            with h5py.File(radiative, "r+") as handle:
                handle["dimensions/y"][...] = [7, 4, 1]
                fields = handle["t0_fields"]
                density = fields["density"]
                pressure = fields.create_dataset("pressure", data=density[...] + 5)
                for name, value in density.attrs.items():
                    pressure.attrs[name] = value
                fields.attrs["field_names"] = ["density", "pressure"]
        cls.original = {
            str(path.relative_to(cls.data)): path.read_bytes()
            for path in cls.data.rglob("*.h5")
        }
        build_configuration = train_well.build_configuration

        def small_configuration(*args, **kwargs):
            config = build_configuration(*args, **kwargs)
            config["models"] = small_model_parameters()
            return config

        arguments = [
            str(SCRIPT),
            "--data-root",
            str(cls.data),
            "--output-root",
            str(cls.output),
            "--history",
            "2",
            "--rollout-steps",
            "1",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--accelerator",
            "cpu",
            "--seeds",
            "17",
            "--plot-count",
            "1",
            "--gif-stride",
            "1",
        ]
        cls.console = io.StringIO()
        with (
            patch("sys.argv", arguments),
            patch.object(
                train_well, "build_configuration", side_effect=small_configuration
            ),
            redirect_stdout(cls.console),
        ):
            train_well.main()
        cls.runs = {}
        for dataset in cls.datasets:
            config = cls.output / "configs" / dataset / "seed-17.json"
            cls.runs[dataset] = train_well.campaign_runs(load_comparison(config))

    def test_cli_trains_six_independently_owned_models(self):
        """This test aims to verify that one CLI call trains all three models for both datasets.

        Test ID: WFULL01
        Given: Native scalar/vector flow and masked acoustic roles with one CPU epoch and one seed.
        When: Run the actual CLI, replacing only model sizes with small real architectures.
        Expect: Six distinct validation-best checkpoints and completed FNO/SNO/LSNO runs.
        Why: Separate mocked physics and real training tests do not establish their complete connection.
        """
        checkpoints = []
        for dataset, runs in self.runs.items():
            self.assertEqual(
                [settings["model"]["model"] for settings, _, _ in runs],
                ["fno", "sno", "lsno"],
            )
            for settings, directory, checkpoint in runs:
                with self.subTest(dataset=dataset, model=settings["model"]["model"]):
                    self.assertTrue(checkpoint.is_file())
                    self.assertEqual(
                        json.loads((directory / "run.json").read_text())["status"],
                        "completed",
                    )
                    checkpoints.append(checkpoint.resolve())
        self.assertEqual(len(set(checkpoints)), 6)

    def test_real_forecasts_score_every_test_trajectory_with_default_physics(self):
        """This test aims to verify that actual trained forecasts receive complete physical scoring.

        Test ID: WFULL02
        Given: Two native test records per problem, with all four acoustic defaults including harmonic.
        When: Inspect reports and numeric arrays produced by the unmocked CLI pipeline.
        Expect: Every model has all records and remaining steps, float64 finite physics and matching identities.
        Why: A script must not stop at training or silently omit diagnostics when it evaluates real operators.
        """
        expected = {
            self.datasets[0]: {
                "mass",
                "mass_balance",
                "momentum_x",
                "momentum_y",
                "kinetic_energy",
                "enstrophy",
                "vorticity",
                "density_nonpositive_fraction",
                "pressure_nonpositive_fraction",
            },
            self.datasets[1]: {"amplitude", "phase", "harmonic", "pressure_power"},
        }
        for dataset, runs in self.runs.items():
            steps = 2 if dataset == self.datasets[0] else 3
            for settings, directory, _ in runs:
                with self.subTest(dataset=dataset, model=settings["model"]["model"]):
                    report = json.loads(
                        (directory / "evaluation" / "metrics.json").read_text()
                    )
                    snapshot = json.loads((directory / "data.json").read_text())
                    self.assertEqual(report["trajectories"], 2)
                    self.assertEqual(report["forecast_steps"], steps)
                    self.assertEqual(len(snapshot["membership"]["test"]), 2)
                    self.assertEqual(
                        set(report["physical_metrics"]["metrics"]), expected[dataset]
                    )
                    with np.load(
                        directory / "evaluation" / "physical_metrics.npz",
                        allow_pickle=False,
                    ) as archive:
                        self.assertEqual(set(archive.files), expected[dataset])
                        for name in archive.files:
                            self.assertEqual(archive[name].shape, (3, 2, steps))
                            self.assertEqual(archive[name].dtype, np.float64)
                            self.assertTrue(np.isfinite(archive[name]).all())

    def test_cli_publishes_seed_comparisons_and_physical_result_tables(self):
        """This test aims to verify that the CLI aggregates its actual trained physical reports.

        Test ID: WFULL03
        Given: Completed one-seed flow and acoustic evaluations for all three models.
        When: Inspect each dataset's final aggregate report.
        Expect: The correct seed/model population, physical table metrics and zero single-seed uncertainty.
        Why: Producing per-model metrics alone is insufficient for the requested experiment comparisons.
        """
        for dataset in self.datasets:
            output = self.output / dataset / "evaluation"
            report = json.loads((output / "metrics.json").read_text())
            self.assertEqual(report["seeds"], [17])
            self.assertEqual(set(report["models"]), {"FNO", "SNO", "LSNO"})
            for label, model in report["models"].items():
                with self.subTest(dataset=dataset, model=label):
                    physical = model["physical_metrics"]["metrics"]
                    self.assertTrue(physical)
                    for name in physical:
                        metric = model["metrics"][f"physical_{name}_final_error"]
                        self.assertGreaterEqual(metric["mean"], 0)
                        self.assertEqual(metric["seed_std"], 0)
                    self.assertTrue(
                        (output / f"{label.lower()}-physical_metrics.npz").is_file()
                    )
            self.assertTrue((output / "metrics.csv").is_file())
            self.assertTrue((output / "metrics.png").is_file())

    def test_cli_renders_individual_examples_and_dedicated_comparison_plots(self):
        """This test aims to verify that the complete CLI produces real forecast and metric images.

        Test ID: WFULL04
        Given: One requested field example per model with GIF stride one.
        When: Complete actual training, test scoring and aggregation for both datasets.
        Expect: Individual PNG/GIF forecasts, dedicated physical plots and aggregate rollout/loss figures.
        Why: Existing report numbers do not prove that the script invokes its plotting and animation stages.
        """
        for dataset, runs in self.runs.items():
            for settings, directory, _ in runs:
                with self.subTest(dataset=dataset, model=settings["model"]["model"]):
                    evaluation = directory / "evaluation"
                    png = evaluation / "plots" / "trajectory-0000-channel-000.png"
                    gif = evaluation / "plots" / "trajectory-0000-channel-000.gif"
                    self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                    self.assertIn(gif.read_bytes()[:6], (b"GIF87a", b"GIF89a"))
                    self.assertTrue(list((evaluation / "physics").glob("*.png")))
            aggregate = self.output / dataset / "evaluation"
            for filename in ("rollout.png", "loss.png", "metrics.png"):
                self.assertEqual(
                    (aggregate / filename).read_bytes()[:8], b"\x89PNG\r\n\x1a\n"
                )
            self.assertTrue(list((aggregate / "physics").glob("*.png")))

    def test_full_training_and_reporting_preserve_every_native_file_byte(self):
        """This test aims to verify that complete CLI execution preserves its native inputs.

        Test ID: WFULL05
        Given: Exact bytes of all six official HDF5 role files before invoking the CLI.
        When: Train six real operators and produce all reports, plots and animations.
        Expect: Identical native filenames and bytes afterward.
        Why: Reading fields, masks and frequency metadata must not mutate the authoritative source collection.
        """
        current = {
            str(path.relative_to(self.data)): path.read_bytes()
            for path in self.data.rglob("*.h5")
        }
        self.assertEqual(current, self.original)
