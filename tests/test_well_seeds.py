"""Exercise explicit seeded Well campaigns and their real three-model aggregates."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from operatorbench.experiments.experiment_config import load_comparison

from test_train_well_script import (
    SCRIPT,
    header_collection,
    small_model_parameters,
    train_well,
)
from test_well_baseline import baseline_spec, raw_bytes


def cli_arguments(data_root, output, *extra):
    """Select inexpensive native-header configurations before optional seed controls."""
    return [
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
        *extra,
    ]


class WellSeedConfigurationTests(unittest.TestCase):
    def test_explicit_seeds_create_independent_configurations_for_both_datasets(self):
        """This test aims to verify that requested Well seeds own separate campaign configurations.

        Test ID: WSEED01
        Given: Complete five-frame headers for both problems and explicit seeds 5 and 11.
        When: Generate configurations while training and aggregation deliberately fail if called.
        Expect: Four configurations record the selected seed and a distinct dataset/seed artifact root.
        Why: Repeated training must not overwrite another seed's weights, statistics or saved membership.
        """
        with tempfile.TemporaryDirectory(prefix="well-seeds-config-") as temporary:
            root = Path(temporary)
            data_root, output = root / "datasets", root / "output"
            for dataset in train_well.DATASETS:
                header_collection(data_root / dataset, dataset)
            arguments = cli_arguments(
                data_root, output, "--seeds", "5", "11", "--write-configs-only"
            )
            with (
                patch("sys.argv", arguments),
                patch.object(
                    train_well,
                    "run_dataset",
                    side_effect=AssertionError("unexpected training"),
                ) as train,
                patch.object(
                    train_well,
                    "aggregate_seed_reports",
                    side_effect=AssertionError("unexpected aggregation"),
                ) as aggregate,
            ):
                train_well.main()
            train.assert_not_called()
            aggregate.assert_not_called()
            paths = sorted((output / "configs").glob("*/*.json"))
            self.assertEqual(len(paths), 4)
            artifact_paths = []
            for dataset in train_well.DATASETS:
                for seed in (5, 11):
                    path = output / "configs" / dataset / f"seed-{seed}.json"
                    configuration = json.loads(path.read_text())
                    self.assertEqual(configuration["run"]["seed"], seed)
                    case = configuration["data"]["cases"][0]
                    self.assertEqual(
                        Path(case["source"]["data_path"]), data_root / dataset
                    )
                    self.assertEqual(
                        Path(case["artifact_path"]), output / dataset / f"seed-{seed}"
                    )
                    self.assertEqual(case["split"], {"policy": "official"})
                    artifact_paths.append(case["artifact_path"])
            self.assertEqual(len(set(artifact_paths)), 4)

    def test_default_seeds_prepare_three_repeated_runs(self):
        """This test aims to verify that the default Well command declares three independent seeds.

        Test ID: WSEED02
        Given: Native Helmholtz headers and no explicit seed argument.
        When: Generate that dataset's configurations without running models.
        Expect: Seeds 17, 29 and 43 are present in their own configuration files.
        Why: The documented default must perform repeated trials rather than a single unlabelled fit.
        """
        with tempfile.TemporaryDirectory(prefix="well-seeds-default-") as temporary:
            root = Path(temporary)
            data_root, output = root / "datasets", root / "output"
            dataset = "helmholtz_staircase"
            header_collection(data_root / dataset, dataset)
            arguments = cli_arguments(
                data_root, output, "--dataset", dataset, "--write-configs-only"
            )
            with patch("sys.argv", arguments):
                train_well.main()
            configurations = [
                json.loads(path.read_text())
                for path in (output / "configs" / dataset).glob("*.json")
            ]
            self.assertEqual(
                {configuration["run"]["seed"] for configuration in configurations},
                {17, 29, 43},
            )

    def test_duplicate_seeds_fail_before_output_is_created(self):
        """This test aims to verify that repeated seed identities are rejected before configuration writes.

        Test ID: WSEED03
        Given: Valid Helmholtz headers, a new output root and requested seeds 17, 17.
        When: Request configuration-only preparation.
        Expect: Duplicate-seed validation fails and the output root remains absent.
        Why: Counting the same fitted model twice would distort seed averages and their variability.
        """
        with tempfile.TemporaryDirectory(prefix="well-seeds-duplicate-") as temporary:
            root = Path(temporary)
            data_root, output = root / "datasets", root / "output"
            dataset = "helmholtz_staircase"
            header_collection(data_root / dataset, dataset)
            arguments = cli_arguments(
                data_root,
                output,
                "--dataset",
                dataset,
                "--seeds",
                "17",
                "17",
                "--write-configs-only",
            )
            with patch("sys.argv", arguments):
                with self.assertRaises((ValueError, SystemExit)):
                    train_well.main()
            self.assertFalse(output.exists())

    def test_seed_range_failures_precede_all_configuration_writes(self):
        """This test aims to verify that out-of-range Well seeds cannot leave partial configurations.

        Test ID: WSEED04
        Given: Valid headers, a valid first seed and a second seed below zero or above uint32 range.
        When: Prepare configurations for the requested seed sequence.
        Expect: The invalid seed raises before any output directory is created.
        Why: Multi-seed preflight must reject a bad later trial before persisting earlier trials.
        """
        for invalid in (-1, 2**32):
            with (
                self.subTest(seed=invalid),
                tempfile.TemporaryDirectory(prefix="well-seeds-range-") as temporary,
            ):
                root = Path(temporary)
                data_root, output = root / "datasets", root / "output"
                dataset = "helmholtz_staircase"
                header_collection(data_root / dataset, dataset)
                arguments = cli_arguments(
                    data_root,
                    output,
                    "--dataset",
                    dataset,
                    "--seeds",
                    "17",
                    str(invalid),
                    "--write-configs-only",
                )
                with patch("sys.argv", arguments):
                    with self.assertRaises((ValueError, SystemExit)):
                        train_well.main()
                self.assertFalse(output.exists())

    def test_partial_seed_resume_aggregates_only_after_all_requested_runs(self):
        """This test aims to verify that interrupted repeated trials resume before their aggregate is published.

        Test ID: WSEED05
        Given: Helmholtz headers, an existing seed-17 campaign and an untouched seed-29 destination.
        When: Resume seeds 17 and 29 with execution and aggregation replaced by ordered observers.
        Expect: Seed 17 resumes, seed 29 starts, then aggregation receives exactly their two reports.
        Why: A partially completed command must finish its requested trials before reporting seed averages.
        """
        with tempfile.TemporaryDirectory(prefix="well-seeds-resume-") as temporary:
            root = Path(temporary)
            data_root, output = root / "datasets", root / "output"
            dataset = "helmholtz_staircase"
            header_collection(data_root / dataset, dataset)
            campaign = (
                output
                / dataset
                / "seed-17"
                / "comparisons"
                / "well-history-2-rollout-1-stride-1"
            )
            campaign.mkdir(parents=True)
            reports = {
                seed: output / dataset / f"seed-{seed}" / "report" for seed in (17, 29)
            }
            events = []

            def run(path, **kwargs):
                seed = json.loads(path.read_text())["run"]["seed"]
                events.append(("run", seed, kwargs["resume"]))
                return reports[seed]

            def aggregate(selected, destination):
                events.append(("aggregate", dict(selected), destination))
                return destination

            arguments = cli_arguments(
                data_root,
                output,
                "--dataset",
                dataset,
                "--seeds",
                "17",
                "29",
                "--resume",
            )
            with (
                patch("sys.argv", arguments),
                patch.object(train_well, "run_dataset", side_effect=run),
                patch.object(
                    train_well, "aggregate_seed_reports", side_effect=aggregate
                ),
            ):
                train_well.main()
            self.assertEqual(
                events,
                [
                    ("run", 17, True),
                    ("run", 29, False),
                    ("aggregate", reports, output / dataset / "evaluation"),
                ],
            )

    def test_unselected_seed_cannot_satisfy_resume_requirement(self):
        """This test aims to verify that an unrelated existing seed is not silently included in a resume.

        Test ID: WSEED06
        Given: An existing seed-17 directory but a command selecting only seed 29.
        When: Request resume while training deliberately fails if invoked.
        Expect: Missing selected campaigns raise without changing the existing directory tree.
        Why: Seed discovery must follow the explicit request instead of sweeping unrelated saved trials into results.
        """
        with tempfile.TemporaryDirectory(prefix="well-seeds-unselected-") as temporary:
            root = Path(temporary)
            data_root, output = root / "datasets", root / "output"
            dataset = "helmholtz_staircase"
            header_collection(data_root / dataset, dataset)
            campaign = (
                output
                / dataset
                / "seed-17"
                / "comparisons"
                / "well-history-2-rollout-1-stride-1"
            )
            campaign.mkdir(parents=True)
            before = sorted(str(path.relative_to(output)) for path in output.rglob("*"))
            arguments = cli_arguments(
                data_root, output, "--dataset", dataset, "--seeds", "29", "--resume"
            )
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
            self.assertEqual(
                sorted(str(path.relative_to(output)) for path in output.rglob("*")),
                before,
            )


class WellSeedWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="well-seeds-workflow-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        baseline_spec(cls.root)
        cls.native_bytes = raw_bytes(cls.root)
        cls.reports, cls.runs = {}, {}
        for seed in (17, 29):
            configuration = train_well.build_configuration(
                "helmholtz_staircase",
                cls.root / "raw",
                cls.root / f"seed-{seed}",
                history=2,
                rollout_steps=1,
                epochs=1,
                batch_size=4,
                accelerator="cpu",
                seed=seed,
            )
            configuration["models"] = small_model_parameters()
            path = cls.root / f"seed-{seed}.json"
            path.write_text(json.dumps(configuration), encoding="utf-8")
            cls.reports[seed] = train_well.run_dataset(path, device="cpu", plot_count=0)
            cls.runs[seed] = train_well.campaign_runs(load_comparison(path))
        cls.output = train_well.aggregate_seed_reports(
            cls.reports, cls.root / "evaluation"
        )

    def test_repeated_trials_train_six_independently_owned_checkpoints(self):
        """This test aims to verify that both seeds independently train all three native masked models.

        Test ID: WSEED07
        Given: Two actual one-epoch CPU campaigns on the same official two-record Helmholtz test population.
        When: Inspect each model's saved seed, checkpoint ownership and learned lifting weights.
        Expect: Six distinct checkpoints exist and each architecture has different lifting weights across seeds.
        Why: A seed comparison requires independent fits while preserving one shared scientific data task.
        """
        checkpoints = []
        states = {}
        snapshots = []
        for seed, runs in self.runs.items():
            self.assertEqual(
                {settings["model"]["model"] for settings, _, _ in runs},
                {"fno", "sno", "lsno"},
            )
            for settings, directory, checkpoint in runs:
                self.assertEqual(settings["run"]["seed"], seed)
                self.assertEqual(checkpoint.parent, directory / "checkpoints")
                self.assertTrue(checkpoint.is_file())
                checkpoints.append(checkpoint)
                states[seed, settings["model"]["model"]] = torch.load(
                    checkpoint,
                    map_location="cpu",
                    weights_only=True,
                )["state_dict"]
                snapshots.append(json.loads((directory / "data.json").read_text()))
        self.assertEqual(len(set(checkpoints)), 6)
        self.assertTrue(all(snapshot == snapshots[0] for snapshot in snapshots))
        for model in ("fno", "sno", "lsno"):
            first, second = states[17, model], states[29, model]
            lifting_weights = [
                name
                for name, value in first.items()
                if ("lifting." in name or "lift." in name)
                and name.endswith("weight")
                and torch.is_tensor(value)
            ]
            self.assertTrue(lifting_weights, model)
            self.assertTrue(
                any(
                    not torch.equal(first[name], second[name])
                    for name in lifting_weights
                ),
                model,
            )

    def test_aggregate_scalar_metrics_equal_actual_seed_mean_and_variability(self):
        """This test aims to verify that actual three-model reports average the complete-test metric over seeds.

        Test ID: WSEED08
        Given: Completed seed-17 and seed-29 model reports with two complete three-step test trajectories each.
        When: Compare aggregate scalar metrics with NumPy reductions of the individual seed reports.
        Expect: Every architecture's full relative L2, L1 and L2 have the exact seed mean and population std.
        Why: The public comparison must summarize independent trials rather than report only the last trial.
        """
        aggregate = json.loads((self.output / "metrics.json").read_text())
        self.assertEqual(aggregate["seeds"], [17, 29])
        self.assertEqual(aggregate["trajectories"], 2)
        self.assertEqual(aggregate["forecast_steps"], 3)
        self.assertEqual(set(aggregate["models"]), {"FNO", "SNO", "LSNO"})
        for label in aggregate["models"]:
            for metric in ("full_relative_l2", "l1", "l2"):
                seed_values = []
                for seed in (17, 29):
                    summary = json.loads(
                        (self.reports[seed] / "metrics.json").read_text()
                    )
                    seed_values.append(summary["models"][label][f"{metric}_mean"])
                actual = aggregate["models"][label]["metrics"][metric]
                np.testing.assert_allclose(
                    actual["mean"], np.mean(seed_values), rtol=1e-12
                )
                np.testing.assert_allclose(
                    actual["seed_std"], np.std(seed_values), rtol=1e-12, atol=1e-14
                )

    def test_repeated_training_and_aggregation_preserve_all_native_bytes(self):
        """This test aims to verify that repeated Well training and aggregate reports leave native data immutable.

        Test ID: WSEED09
        Given: A byte snapshot taken before either seeded three-model campaign.
        When: Compare native filenames and contents after both fits and their aggregate evaluation.
        Expect: Every raw filename and byte is unchanged.
        Why: Repeated runs must store their derived artifacts independently from authoritative external data.
        """
        self.assertEqual(raw_bytes(self.root), self.native_bytes)

    def test_rollout_comparison_retains_trajectory_and_seed_variation_separately(self):
        """This test aims to verify that full rollout curves average seeds before measuring test-trajectory spread.

        Test ID: WSEED10
        Given: Each fitted seed retains an independent two-trajectory by three-step relative-error matrix.
        When: Compare saved curves with direct NumPy reductions of all six model/seed matrices.
        Expect: The mean averages both axes, trajectory std uses seed-averaged records, and seed std uses record-averaged trials.
        Why: Variation across scientific test trajectories and variation across training seeds describe different outcomes.
        """
        aggregate = json.loads((self.output / "metrics.json").read_text())
        for model in ("fno", "sno", "lsno"):
            matrices = []
            for seed in (17, 29):
                settings, directory, _ = next(
                    run for run in self.runs[seed] if run[0]["model"]["model"] == model
                )
                matrix = np.load(
                    directory / "evaluation" / "per_trajectory_step_errors.npy",
                    allow_pickle=False,
                )
                self.assertEqual(matrix.shape, (2, 3))
                matrices.append(matrix)
            errors = np.stack(matrices)
            actual = aggregate["models"][model.upper()]
            np.testing.assert_allclose(
                actual["relative_l2_per_step_mean"],
                errors.mean(axis=(0, 1)),
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                actual["relative_l2_per_step_trajectory_std"],
                errors.mean(axis=0).std(axis=0),
                rtol=1e-12,
                atol=1e-14,
            )
            np.testing.assert_allclose(
                actual["relative_l2_per_step_seed_std"],
                errors.mean(axis=1).std(axis=0),
                rtol=1e-12,
                atol=1e-14,
            )

    def test_aggregate_publishes_all_model_and_combined_curve_artifacts(self):
        """This test aims to verify that repeated Well campaigns publish individual and combined comparison plots.

        Test ID: WSEED11
        Given: Completed two-seed FNO, SNO and LSNO reports with saved training and test curves.
        When: Inspect the aggregate directory's curve figures and machine-readable tables.
        Expect: Every model has a rollout PNG alongside combined metrics/loss PNGs and seed-aware metric/curve CSVs.
        Why: Averaged scientific comparisons must remain available both visually and as reusable numerical results.
        """
        for name in (
            "fno-rollout.png",
            "sno-rollout.png",
            "lsno-rollout.png",
            "rollout.png",
            "metrics.png",
            "loss.png",
        ):
            path = self.output / name
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), name)
        for name in (
            "metrics.csv",
            "per_seed_metrics.csv",
            "per_step.csv",
            "loss_curves.csv",
        ):
            self.assertGreater(
                len((self.output / name).read_text().splitlines()), 1, name
            )

    def test_campaign_rejects_a_model_saved_under_another_seed(self):
        """This test aims to verify that campaign discovery checks the seed recorded in every model run.

        Test ID: WSEED12
        Given: A seed-17 campaign whose saved FNO configuration is temporarily relabelled seed 29.
        When: Resolve that campaign's explicit model run list.
        Expect: Seed selection mismatch raises instead of accepting the relabelled weights.
        Why: Directory names alone cannot establish which independent trial produced a checkpoint.
        """
        _, directory, _ = self.runs[17][0]
        path = directory / "config.json"
        original = path.read_bytes()
        changed = json.loads(original)
        changed["run"]["seed"] = 29
        try:
            path.write_text(json.dumps(changed), encoding="utf-8")
            plan = load_comparison(self.root / "seed-17.json")
            with self.assertRaisesRegex(ValueError, "seed.*selection|selection.*seed"):
                train_well.campaign_runs(plan)
        finally:
            path.write_bytes(original)
