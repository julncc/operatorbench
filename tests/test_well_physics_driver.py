"""Exercise optional physical reports through real native Well reads, without fits.

Only checkpoint/model restoration and the predictor are replaced: the predictor
returns a declared constant multiple of physical-unit native targets. HDF5 reads,
official membership, diagnostic computations, summaries and figures remain real.
"""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from operatorbench.data.case_data import load_source_case
from operatorbench.data.data_config import parse_case_config

from test_train_well_script import SCRIPT, header_collection, train_well
from test_trajectories import write_well_fixture
from test_well_baseline import baseline_spec, raw_bytes


def report_case(root, case, label, factor, selection, *, suffix=None, figures=None):
    """Run the genuine report path using an explicitly scaled deterministic forecast."""
    directory = case.path / "runs" / (suffix or label.lower())
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = case.snapshot
    (directory / "data.json").write_text(json.dumps(snapshot), encoding="utf-8")
    settings = {
        "data": {
            "workers": 1,
            "cases": [
                {
                    "name": case.name,
                    "artifact_path": str(case.path),
                    "source": snapshot["source"],
                    "split": snapshot["split"],
                    "task": snapshot["task"],
                    "folds": [0],
                }
            ],
        },
        "model": {"model": label.lower(), "parameters": {}},
        "training": {"normalization": "max_abs"},
        "run": {"seed": 17, "case": case.name, "fold": 0, "test_checkpoint": "best"},
    }
    checkpoint = directory / "checkpoints" / "best-epoch=0.ckpt"
    original_save = train_well.save_figure

    def capture(figure, path):
        if figures is not None:
            figures[str(path)] = [
                text.get_text() for axis in figure.axes for text in axis.texts
            ]
        return original_save(figure, path)

    def forecast(model, device, values, history, **kwargs):
        return np.asarray(
            values[history:].numpy() * np.float32(factor), dtype=np.float32
        )

    with (
        patch.object(train_well, "_checkpoint", return_value=checkpoint),
        patch.object(train_well, "build_model", return_value=object()),
        patch.object(
            train_well,
            "restore_prediction_model",
            return_value=(object(), np.array([1e9])),
        ),
        patch.object(train_well, "predict_trajectory", side_effect=forecast),
        patch.object(train_well, "save_figure", side_effect=capture),
    ):
        report = train_well.evaluate_test(
            settings,
            directory,
            device="cpu",
            plot_count=0,
            physical_metrics=selection,
        )
    metrics = directory / "metrics" / "version_0" / "metrics.csv"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    with metrics.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "epoch",
                "train/task_per_step",
                "val/task_per_step",
                "val/relative_l2_full",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "epoch": 0,
                "train/task_per_step": factor,
                "val/task_per_step": 2 * factor,
                "val/relative_l2_full": factor / 2,
            }
        )
    return (settings, directory, checkpoint), report


class WellPhysicalReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="well-physics-driver-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.case = load_source_case(baseline_spec(cls.root), 0)
        cls.native = raw_bytes(cls.root)
        cls.selection = {"metrics": ["amplitude", "pressure_power"]}
        cls.runs, cls.reports, cls.figures = [], {}, {}
        cls.factors = {"FNO": 1.25, "SNO": 1.5, "LSNO": 1.75}
        for label, factor in cls.factors.items():
            run, report = report_case(
                cls.root, cls.case, label, factor, cls.selection, figures=cls.figures
            )
            cls.runs.append(run)
            cls.reports[label] = report
        cls.comparison = train_well.compare_reports(
            cls.runs,
            cls.reports,
            cls.case,
            cls.case.path / "comparison",
            caches={},
            plot_count=0,
            gif_stride=1,
        )

    def test_only_selected_physical_diagnostics_are_saved(self):
        """This test aims to verify that the native report path computes only its selected diagnostics.

        Test ID: WPHY01
        Given: Real Helmholtz HDF5 roles and an amplitude/pressure-power selection without omega metadata.
        When: Inspect every mocked-model report after genuine physical scoring.
        Expect: Exactly those two observables cover both official test records and all three forecast steps.
        Why: Optional diagnostics must not silently invoke unselected metadata-dependent computations.
        """
        for label, report in self.reports.items():
            with self.subTest(model=label):
                summary = json.loads((report / "metrics.json").read_text())
                self.assertEqual(
                    summary["physical_metrics"]["selection"]["metrics"],
                    ["amplitude", "pressure_power"],
                )
                self.assertEqual(
                    set(summary["physical_metrics"]["metrics"]),
                    {"amplitude", "pressure_power"},
                )
                with np.load(
                    report / "physical_metrics.npz", allow_pickle=False
                ) as arrays:
                    self.assertEqual(set(arrays.files), {"amplitude", "pressure_power"})
                    self.assertTrue(
                        all(arrays[name].shape == (3, 2, 3) for name in arrays.files)
                    )

    def test_saved_physical_arrays_match_independent_native_unit_calculations(self):
        """This test aims to verify that native pressure measurements are saved in physical units.

        Test ID: WPHY02
        Given: Real native pressure, its exact binary mask, and an FNO predictor multiplying targets by 1.25.
        When: Compare saved prediction/reference/error arrays with direct NumPy area-weighted calculations.
        Expect: Amplitude and pressure-power curves match native units despite a deliberately unrelated restored scale.
        Why: Reporting must not normalize fields again or include sanitized solid cells in fluid integrals.
        """
        amplitude, power = [], []
        for index in range(self.case.role_count("test")):
            trajectory = self.case.test[index]
            fluid = trajectory.static_values[..., 0] == 1
            values = trajectory.targets.astype(np.float64)
            pressure = values[..., 0] + 1j * values[..., 1]
            squared = np.abs(pressure[:, fluid]) ** 2
            rms = np.sqrt(squared.mean(axis=1))
            area = abs(
                float(trajectory.x[1] - trajectory.x[0])
                * float(trajectory.y[1] - trajectory.y[0])
            )
            integral = squared.sum(axis=1) * area
            amplitude.append(np.stack((1.25 * rms, rms, 0.25 * rms)))
            power.append(
                np.stack((1.25**2 * integral, integral, (1.25**2 - 1) * integral))
            )
        with np.load(
            self.reports["FNO"] / "physical_metrics.npz", allow_pickle=False
        ) as arrays:
            np.testing.assert_allclose(
                arrays["amplitude"], np.stack(amplitude, axis=1), rtol=1e-12
            )
            np.testing.assert_allclose(
                arrays["pressure_power"], np.stack(power, axis=1), rtol=1e-12
            )
            self.assertGreater(float(arrays["amplitude"][1].min()), 1000)

    def test_selected_physics_have_dedicated_plots_and_main_csv_rows(self):
        """This test aims to verify that selected physical diagnostics appear in ordinary report artifacts.

        Test ID: WPHY03
        Given: Completed native amplitude and pressure-power reports.
        When: Inspect dedicated PNGs and the main per-model metric CSV.
        Expect: Both selected plots and final/rollout error rows exist without unselected physics rows.
        Why: Physical computations must be visible in the same reviewable outputs as forecast errors.
        """
        report = self.reports["FNO"]
        self.assertEqual(
            {path.name for path in (report / "physics").glob("*.png")},
            {"amplitude.png", "pressure_power.png"},
        )
        with (report / "metrics.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        physical = {
            row["metric"] for row in rows if row["metric"].startswith("physics/")
        }
        self.assertEqual(
            physical,
            {
                f"physics/{name}/{reduction}_error"
                for name in ("amplitude", "pressure_power")
                for reduction in ("final", "rollout")
            },
        )

    def test_main_metric_figure_contains_the_selected_physical_table_rows(self):
        """This test aims to verify that the actual main metric renderer includes physical measurements.

        Test ID: WPHY04
        Given: An FNO report whose metric figure is captured immediately before genuine PNG publication.
        When: Inspect the plotted table text.
        Expect: Amplitude and pressure-power final-error labels appear in the ordinary metric figure.
        Why: CSV integration alone does not establish that the requested comparison tables show physical errors.
        """
        path = self.reports["FNO"] / "metrics.png"
        text = " ".join(" ".join(self.figures[str(path)]).split())
        self.assertIn("Fluid pressure amplitude RMS", text)
        self.assertIn("pressure amplitude squared", text)
        self.assertIn("final error", text)
        self.assertTrue(path.is_file())

    def test_native_files_remain_unchanged_after_physical_reports_and_comparisons(self):
        """This test aims to verify that native HDF5 data remain unchanged during physical evaluation.

        Test ID: WPHY05
        Given: Original bytes recorded before evaluating all three model labels and their comparison.
        When: Read the same native collection after report publication.
        Expect: Every original native filename and byte is identical.
        Why: Sanitization, masking and diagnostic integration are runtime operations, never source edits.
        """
        self.assertEqual(raw_bytes(self.root), self.native)

    def test_comparison_reports_include_every_models_selected_physics(self):
        """This test aims to verify that model comparisons retain matching physical metrics for all models.

        Test ID: WPHY06
        Given: Real native reports for FNO, SNO and LSNO with three distinct deterministic forecast factors.
        When: Inspect combined summaries, metric CSVs and physical comparison plots.
        Expect: All three models retain both observables and corresponding final/rollout errors.
        Why: Physical diagnostics must support complete model comparisons on the same official population.
        """
        summary = json.loads((self.comparison / "metrics.json").read_text())
        self.assertEqual(set(summary["models"]), {"FNO", "SNO", "LSNO"})
        with (self.comparison / "metrics.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        for label in self.factors:
            self.assertEqual(
                set(summary["models"][label]["physical_metrics"]["metrics"]),
                {"amplitude", "pressure_power"},
            )
            self.assertEqual(
                sum(
                    row["model"] == label and row["metric"].startswith("physics/")
                    for row in rows
                ),
                4,
            )
        self.assertEqual(
            {path.name for path in (self.comparison / "physics").glob("*.png")},
            {"amplitude.png", "pressure_power.png"},
        )

    def test_mismatched_physics_selection_fails_before_comparison_publication(self):
        """This test aims to verify that model comparisons reject mismatched physical selections before writes.

        Test ID: WPHY07
        Given: FNO/LSNO reports select amplitude and power while a separate SNO report selects amplitude alone.
        When: Request their combined comparison.
        Expect: A selection error before the output directory or partial CSV/JSON files are created.
        Why: Publishing partial comparisons would make incompatible scientific evaluations appear complete.
        """
        run, report = report_case(
            self.root,
            self.case,
            "SNO",
            1.5,
            {"metrics": ["amplitude"]},
            suffix="sno-subset",
        )
        runs = [self.runs[0], run, self.runs[2]]
        reports = {**self.reports, "SNO": report}
        output = self.case.path / "mismatched-comparison"
        with self.assertRaisesRegex(ValueError, "physical metric selection"):
            train_well.compare_reports(
                runs, reports, self.case, output, caches={}, plot_count=0, gif_stride=1
            )
        self.assertFalse(output.exists())

    def test_selected_harmonic_metric_requires_frequency_from_the_native_record(self):
        """This test aims to verify that metadata-dependent physics failures remain explicit in the driver.

        Test ID: WPHY08
        Given: Legacy Helmholtz HDF5 fixtures without omega and an explicitly selected harmonic diagnostic.
        When: Run the physical evaluation path using the deterministic forecast.
        Expect: A useful error requires provenance omega or an explicit override.
        Why: The driver must not silently skip an unavailable physical diagnostic or infer its frequency.
        """
        with self.assertRaisesRegex(
            ValueError, "require omega.*provenance scalars.*explicit omega"
        ):
            report_case(
                self.root,
                self.case,
                "FNO",
                1.25,
                {"metrics": ["harmonic"]},
                suffix="fno-harmonic",
            )

    def test_disabling_physics_removes_owned_artifacts_and_preserves_unrelated_plots(
        self,
    ):
        """This test aims to verify that disabling physics removes its stale owned report artifacts.

        Test ID: WPHY14
        Given: An enabled amplitude/power report and an unrelated genuine PNG copied into its physics directory.
        When: Evaluate the same model artifact path again with physical diagnostics disabled.
        Expect: Owned physical PNGs and NPZ disappear, the unrelated PNG survives, and ordinary metrics remain.
        Why: Stale physical outputs must not misrepresent a disabled evaluation or erase user-owned files.
        """
        suffix = "fno-disabled-replay"
        _, report = report_case(
            self.root, self.case, "FNO", 1.25, self.selection, suffix=suffix
        )
        unrelated = report / "physics" / "unrelated.png"
        original = (report / "physics" / "amplitude.png").read_bytes()
        unrelated.write_bytes(original)
        report_case(self.root, self.case, "FNO", 1.25, {"metrics": []}, suffix=suffix)
        self.assertFalse((report / "physical_metrics.npz").exists())
        self.assertFalse((report / "physics" / "amplitude.png").exists())
        self.assertFalse((report / "physics" / "pressure_power.png").exists())
        self.assertEqual(unrelated.read_bytes(), original)
        summary = json.loads((report / "metrics.json").read_text())
        self.assertNotIn("physical_metrics", summary)
        self.assertIn("full_relative_l2_mean", summary)
        self.assertTrue((report / "metrics.png").is_file())
        with (report / "metrics.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertTrue(any(row["metric"] == "full_relative_l2" for row in rows))
        self.assertFalse(any(row["metric"].startswith("physics/") for row in rows))


class WellPhysicsConfigurationTests(unittest.TestCase):
    def command(self, root, *options):
        data = root / "datasets"
        for dataset in train_well.DATASETS:
            header_collection(data / dataset, dataset)
        return [
            str(SCRIPT),
            "--data-root",
            str(data),
            "--output-root",
            str(root / "output"),
            "--history",
            "2",
            "--rollout-steps",
            "1",
            "--seeds",
            "17",
            "--write-configs-only",
            *options,
        ]

    def test_cli_persists_explicit_per_dataset_physics_profile(self):
        """This test aims to verify that configuration-only mode saves the declared physical profile.

        Test ID: WPHY09
        Given: A profile selecting only Helmholtz amplitude and omitting the radiative problem.
        When: Generate server configurations without training.
        Expect: The saved sidecar retains amplitude and explicitly disables the omitted dataset.
        Why: Selected physical quantities and options must be reproducible independently of model configurations.
        """
        with tempfile.TemporaryDirectory(prefix="well-physics-config-") as temporary:
            root = Path(temporary)
            path = root / "physics.json"
            path.write_text(
                json.dumps({"helmholtz_staircase": {"metrics": ["amplitude"]}})
            )
            arguments = self.command(root, "--physics-config", str(path))
            with patch("sys.argv", arguments):
                train_well.main()
            saved = json.loads(
                (root / "output" / "configs" / "physical-metrics.json").read_text()
            )
            self.assertEqual(saved["helmholtz_staircase"]["metrics"], ["amplitude"])
            self.assertEqual(saved["turbulent_radiative_layer_2D"]["metrics"], [])

    def test_cli_can_disable_all_physical_diagnostics(self):
        """This test aims to verify that --no-physics explicitly disables both problem profiles.

        Test ID: WPHY10
        Given: Both native collections and the physical-diagnostic disabling flag.
        When: Generate server configurations.
        Expect: The saved profile contains no selected metric for either dataset.
        Why: Ordinary forecast experiments must remain runnable without additional physical computations.
        """
        with tempfile.TemporaryDirectory(prefix="well-physics-disabled-") as temporary:
            root = Path(temporary)
            with patch("sys.argv", self.command(root, "--no-physics")):
                train_well.main()
            saved = json.loads(
                (root / "output" / "configs" / "physical-metrics.json").read_text()
            )
            self.assertTrue(all(profile["metrics"] == [] for profile in saved.values()))

    def test_cli_rejects_invalid_physics_before_creating_output(self):
        """This test aims to verify that invalid physical selections fail before configuration publication.

        Test ID: WPHY11
        Given: A profile requests the unavailable Helmholtz acoustic_flux metric.
        When: Generate configuration files.
        Expect: A supported-selection error without creating the chosen output root.
        Why: Rejected diagnostics must not leave a partially configured experiment behind.
        """
        with tempfile.TemporaryDirectory(prefix="well-physics-invalid-") as temporary:
            root = Path(temporary)
            path = root / "physics.json"
            path.write_text(
                json.dumps({"helmholtz_staircase": {"metrics": ["acoustic_flux"]}})
            )
            with patch("sys.argv", self.command(root, "--physics-config", str(path))):
                with self.assertRaisesRegex(ValueError, "unsupported physical metrics"):
                    train_well.main()
            self.assertFalse((root / "output").exists())

    def test_cli_reuses_saved_profile_when_no_new_selection_is_given(self):
        """This test aims to verify that restarting configuration mode preserves the saved physical selection.

        Test ID: WPHY12
        Given: Existing model configurations and a saved amplitude-only physical profile.
        When: Invoke the same configuration command without new physics flags.
        Expect: The original sidecar bytes and amplitude-only selection remain unchanged.
        Why: Replays must not silently replace the original scientific metrics with newly chosen defaults.
        """
        with tempfile.TemporaryDirectory(prefix="well-physics-replay-") as temporary:
            root = Path(temporary)
            arguments = self.command(root)
            path = root / "physics.json"
            path.write_text(
                json.dumps({"helmholtz_staircase": {"metrics": ["amplitude"]}})
            )
            with patch("sys.argv", [*arguments, "--physics-config", str(path)]):
                train_well.main()
            sidecar = root / "output" / "configs" / "physical-metrics.json"
            before = sidecar.read_bytes()
            with patch("sys.argv", arguments):
                train_well.main()
            self.assertEqual(sidecar.read_bytes(), before)


class RadiativePhysicalReportingTests(unittest.TestCase):
    def test_native_radiative_mass_and_kinetic_energy_reach_physical_reports(self):
        """This test aims to verify that scalar/vector radiative fields reach physical-unit diagnostics.

        Test ID: WPHY13
        Given: Real native HDF5 density/pressure/velocity on descending uniform y coordinates and a 1.25 forecast factor.
        When: Evaluate mass and kinetic energy through the same driver used for Helmholtz.
        Expect: Saved arrays equal direct area-weighted NumPy integrals of each complete test trajectory.
        Why: Acoustic integration alone cannot establish that the independent fluid problem selects its physical fields correctly.
        """
        with tempfile.TemporaryDirectory(prefix="well-physics-radiative-") as temporary:
            root = Path(temporary)
            dataset = "turbulent_radiative_layer_2D"
            for role, offset in (("train", 100), ("valid", 10000), ("test", 20000)):
                path = root / "raw" / "data" / role / "tiny.h5"
                write_well_fixture(path, dataset_name=dataset, offset=offset)
                with h5py.File(path, "r+") as handle:
                    handle["dimensions/y"][:] = [7, 4, 1]
                    fields = handle["t0_fields"]
                    density = fields["density"]
                    pressure = fields.create_dataset("pressure", data=density[...] + 5)
                    for name, value in density.attrs.items():
                        pressure.attrs[name] = value
                    fields.attrs["field_names"] = np.array(
                        ["density", "pressure"], dtype=h5py.string_dtype()
                    )
            config = train_well.build_configuration(
                dataset,
                root / "raw",
                root / "artifacts",
                history=2,
                rollout_steps=1,
                accelerator="cpu",
            )
            case = load_source_case(parse_case_config(config["data"]["cases"][0]), 0)
            _, report = report_case(
                root, case, "FNO", 1.25, {"metrics": ["mass", "kinetic_energy"]}
            )
            expected_mass, expected_energy = [], []
            for index in range(case.role_count("test")):
                trajectory = case.test[index]
                area = abs(
                    float(trajectory.x[1] - trajectory.x[0])
                    * float(trajectory.y[1] - trajectory.y[0])
                )
                actual = trajectory.targets.astype(np.float64)
                predicted = (trajectory.targets * np.float32(1.25)).astype(np.float64)
                rho = next(
                    i
                    for i, channel in enumerate(trajectory.channels)
                    if channel.field_name == "density"
                )
                velocities = [
                    i
                    for i, channel in enumerate(trajectory.channels)
                    if channel.field_name == "velocity"
                ]
                mass = [
                    values[..., rho].sum(axis=(1, 2)) * area
                    for values in (predicted, actual)
                ]
                energy = [
                    0.5
                    * (
                        values[..., rho] * np.sum(values[..., velocities] ** 2, axis=-1)
                    ).sum(axis=(1, 2))
                    * area
                    for values in (predicted, actual)
                ]
                expected_mass.append(np.stack((*mass, np.abs(mass[0] - mass[1]))))
                expected_energy.append(
                    np.stack((*energy, np.abs(energy[0] - energy[1])))
                )
            with np.load(report / "physical_metrics.npz", allow_pickle=False) as arrays:
                np.testing.assert_allclose(
                    arrays["mass"], np.stack(expected_mass, axis=1), rtol=1e-12
                )
                np.testing.assert_allclose(
                    arrays["kinetic_energy"],
                    np.stack(expected_energy, axis=1),
                    rtol=1e-12,
                )


if __name__ == "__main__":
    unittest.main()
