"""Exercise sliding training windows through saved Well and generated workflows."""

import json
import math
import os
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import lightning.pytorch as pl
import torch

from datum.sources.well import WellCollection
from operatorbench.data.case_data import load_source_case
from operatorbench.data.containers import CaseData, RoleData
from operatorbench.experiments import execution, run_data
from operatorbench.experiments.experiment_config import load_experiment
from operatorbench.inference.prediction import (
    predict_trajectory,
    restore_prediction_model,
)
from operatorbench.models.model_config import build_model
from operatorbench.training.rollout_training import RolloutTraining, TrajectoryData

from test_training import ScaleModel, trainer
from test_training_sources import source_case
from test_well_baseline import baseline_spec, raw_bytes, write_campaign


def write_window_experiment(root, case):
    """Declare one CPU FNO epoch over six one-step windows, four per batch."""
    path = write_campaign(root, case)
    configuration = json.loads(path.read_text())
    parameters = configuration.pop("models")["fno"]
    parameters.update(in_channels=5, out_channels=2)
    configuration.pop("visualization")
    configuration["model"] = {"model": "fno", "parameters": parameters}
    configuration["training"].update(
        rollout_steps=1,
        window_stride=1,
        batch_size=4,
    )
    configuration["run"]["name"] = "sliding-windows"
    path.write_text(json.dumps(configuration), encoding="utf-8")
    return path


def prepared_data_module(module):
    """Supply the rank information used by a single-process Lightning setup."""
    module.trainer = SimpleNamespace(world_size=1, global_rank=0)
    module.setup("fit")
    return module


def distributed_window_case():
    """Encode trajectory and frame identities exactly in each scalar field."""

    def role(start, count):
        identities = tuple(f"record-{index}" for index in range(start, start + count))
        trajectory = torch.arange(start + 1, start + count + 1, dtype=torch.float32)
        values = (
            trajectory[:, None] * 100 + torch.arange(5, dtype=torch.float32)[None, :]
        )
        return RoleData(
            values.reshape(count, 5, 1, 1, 1),
            identities,
            identities,
            ("window-fixture",) * count,
        )

    return CaseData(
        "distributed-windows",
        Path("."),
        0,
        role(0, 3),
        role(3, 2),
        role(5, 2),
        np.arange(5),
        1,
    )


class RecordDistributedWindows(pl.Callback):
    """Record actual rank-consumed windows, sampler epochs and optimizer counts."""

    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        self.epochs = []
        self.samples = []

    def on_train_epoch_start(self, trainer, module):
        self.samples = []

    def on_train_batch_start(self, trainer, module, batch, batch_index):
        self.samples.extend(
            batch[0][:, 0, 0, 0, 0].round().to(torch.int64).cpu().tolist()
        )

    def on_train_epoch_end(self, trainer, module):
        samples = (
            module.all_gather(torch.tensor(self.samples, device=module.device))
            .cpu()
            .tolist()
        )
        sampler = trainer.datamodule.loaders.train.sampler
        epochs = (
            module.all_gather(torch.tensor(sampler.epoch, device=module.device))
            .cpu()
            .tolist()
        )
        steps = (
            module.all_gather(torch.tensor(trainer.global_step, device=module.device))
            .cpu()
            .tolist()
        )
        self.epochs.append(
            {"samples": samples, "sampler_epochs": epochs, "optimizer_steps": steps}
        )

    def on_train_end(self, trainer, module):
        weights = module.all_gather(module.model.weight.detach()).cpu().tolist()
        if trainer.is_global_zero:
            self.path.write_text(
                json.dumps({"epochs": self.epochs, "weights": weights}),
                encoding="utf-8",
            )


class WindowWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="window-workflow-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        environment = patch.dict(
            os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        )
        environment.start()
        cls.addClassCleanup(environment.stop)
        cls.spec = baseline_spec(cls.root)
        cls.case = load_source_case(cls.spec, 0)
        cls.path = write_window_experiment(cls.root, cls.case)
        cls.settings = load_experiment(cls.path)
        cls.native_bytes = raw_bytes(cls.root)
        cls.directory = execution.run_experiment(cls.path, 0)

    def test_fno_optimizer_sees_all_training_windows(self):
        """This test aims to verify that the FNO worker optimizes every training window.

        Test ID: WW01
        Given: Two five-frame native trajectories, history two, rollout one and batch four.
        When: Run one real CPU FNO training epoch and its separate test worker.
        Expect: Six windows produce two optimizer steps and a finite saved test metric.
        Why: Passing a short horizon through configuration must change actual training batches.
        """
        checkpoint = torch.load(
            self.directory / "checkpoints" / "last.ckpt",
            map_location="cpu",
            weights_only=True,
        )
        self.assertEqual(checkpoint["global_step"], 2)
        result = json.loads((self.directory / "result.json").read_text())
        self.assertTrue(math.isfinite(result["test"]["test/relative_l2_full"]))
        self.assertEqual(
            json.loads((self.directory / "run.json").read_text())["status"], "completed"
        )

    def test_saved_test_score_uses_full_fixed_physical_forecast(self):
        """This test aims to verify that windowed training retains full physical test forecasts.

        Test ID: WW02
        Given: A real one-step-trained checkpoint with scales [38,76] and three held-out targets.
        When: Restore its FNO and calculate full-trajectory relative errors independently in NumPy.
        Expect: The mean of both three-step physical errors equals the saved worker test metric.
        Why: Training horizon must not shorten evaluation or move reported errors to scaled units.
        """
        model, scale = restore_prediction_model(
            build_model(self.settings["model"]),
            self.directory / "checkpoints" / "last.ckpt",
            "cpu",
            normalization="max_abs",
        )
        errors = []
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
            self.assertEqual(prediction.shape, (3, 2, 3, 2))
            errors.append(
                np.linalg.norm(prediction - reference) / np.linalg.norm(reference)
            )
        actual = json.loads((self.directory / "result.json").read_text())["test"][
            "test/relative_l2_full"
        ]
        self.assertAlmostEqual(actual, float(np.mean(errors)), places=6)

    def test_windowed_training_scale_includes_late_training_frames(self):
        """This test aims to verify that short training windows preserve full train-only scales.

        Test ID: WW03
        Given: Training extrema [38,76] occur in the last frame, beyond the first training window.
        When: Inspect the statistics fitted before the actual windowed FNO run.
        Expect: Both complete-training extrema are saved and membership excludes held-out records.
        Why: Window length must not truncate normalization fitting or include validation/test values.
        """
        statistics = json.loads((self.directory / "normalization.json").read_text())
        self.assertEqual(statistics["scale"], [38.0, 76.0])
        self.assertEqual(
            statistics["training"], self.case.snapshot["membership"]["train"]
        )

    def test_saved_configuration_records_training_window_policy(self):
        """This test aims to verify that saved experiments declare the training window policy.

        Test ID: WW04
        Given: Explicit training rollout one, stride one and an available five-frame task prefix.
        When: Inspect the actual run's saved resolved configuration and source snapshot.
        Expect: Horizon and stride remain training controls while the task retains all five frames.
        Why: Replaying a run needs both available observations and the distinct optimization horizon.
        """
        settings = json.loads((self.directory / "config.json").read_text())
        snapshot = json.loads((self.directory / "data.json").read_text())
        self.assertEqual(settings["training"]["rollout_steps"], 1)
        self.assertEqual(settings["training"]["window_stride"], 1)
        self.assertEqual(snapshot["task"]["frames"], 5)

    def test_completed_resume_preserves_windows_without_refitting(self):
        """This test aims to verify that completed windowed runs resume their saved policy.

        Test ID: WW05
        Given: A completed FNO experiment with its exact configuration and normalization bytes.
        When: Resume while worker launches and normalization fitting deliberately fail if called.
        Expect: Resume succeeds without launching or refitting and both saved files remain unchanged.
        Why: Completed resume must replay scientific controls without changing data interpretation.
        """
        names = ("config.json", "normalization.json")
        before = {name: (self.directory / name).read_bytes() for name in names}
        with (
            patch.object(
                execution, "_launch", side_effect=AssertionError("unexpected worker")
            ) as launch,
            patch.object(
                execution,
                "_fit_normalization",
                side_effect=AssertionError("unexpected refit"),
            ) as fit,
        ):
            resumed = execution.run_experiment(self.path, 0, resume=True)
        self.assertEqual(resumed, self.directory)
        launch.assert_not_called()
        fit.assert_not_called()
        self.assertEqual(
            {name: (self.directory / name).read_bytes() for name in names}, before
        )

    def test_resume_rejects_changed_window_horizon(self):
        """This test aims to verify that resume rejects a changed training forecast horizon.

        Test ID: WW06
        Given: A completed rollout-one experiment and a new declaration requesting rollout two.
        When: Resume using that changed configuration while source loading deliberately fails if called.
        Expect: Configuration verification rejects the change before reading source values.
        Why: A resumed optimizer must not silently change which training windows it fits.
        """
        changed = json.loads(self.path.read_text())
        changed["training"]["rollout_steps"] = 2
        path = self.root / "changed-horizon.json"
        path.write_text(json.dumps(changed), encoding="utf-8")
        with patch.object(
            execution, "_load_case", side_effect=AssertionError("unexpected read")
        ) as load:
            with self.assertRaisesRegex(ValueError, "config|settings"):
                execution.run_experiment(path, 0, resume=True)
        load.assert_not_called()

    def test_native_window_batch_reads_once_per_trajectory_and_keeps_final_start(self):
        """This test aims to verify that native window batching reuses complete source reads.

        Test ID: WW07
        Given: Six pressure windows from two native trajectories and one geometry mask per trajectory.
        When: Assemble all six windows in one actual source-backed training batch while counting reads.
        Expect: Exactly two reads supply starts 0,1,2 for each identity and the unchanged float masks.
        Why: The last legal start must be trained without rereading HDF5 for every overlapping window.
        """
        original = WellCollection.read
        reads = []

        def observe(collection, identity):
            reads.append(identity)
            return original(collection, identity)

        settings = {
            **self.settings,
            "training": {**self.settings["training"], "batch_size": 6},
        }
        with patch.object(WellCollection, "read", observe):
            case = load_source_case(self.spec, 0, expected=self.case.snapshot)
            module = prepared_data_module(
                run_data._data_module(settings, case, pretraining=False)
            )
            context, targets, static = next(iter(module.train_dataloader()))
        self.assertCountEqual(
            reads, [ref.record_id for ref in self.case.membership.train]
        )
        pairs = sorted(
            zip(context[:, 0, 1, 2, 0].tolist(), targets[:, 0, 1, 2, 0].tolist())
        )
        self.assertEqual(
            pairs,
            [
                (6.0, 12.0),
                (9.0, 15.0),
                (12.0, 18.0),
                (26.0, 32.0),
                (29.0, 35.0),
                (32.0, 38.0),
            ],
        )
        self.assertEqual(tuple(context.shape), (6, 2, 2, 3, 2))
        self.assertEqual(tuple(targets.shape), (6, 1, 2, 3, 2))
        expected_mask = torch.tensor([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
        torch.testing.assert_close(static[..., 0], expected_mask.expand(6, -1, -1))

    def test_native_heldout_roles_keep_initial_history_and_full_targets(self):
        """This test aims to verify that native validation and test roles do not become windows.

        Test ID: WW08
        Given: A rollout-one training declaration and two native trajectories in each held-out role.
        When: Assemble validation and test loaders through the experiment data-module factory.
        Expect: Each role has two samples with original two-frame histories and all three targets.
        Why: Overlapping optimization windows must not change official held-out forecast definitions.
        """
        module = prepared_data_module(
            run_data._data_module(self.settings, self.case, pretraining=False)
        )
        for role, loader in (
            ("val", module.val_dataloader()),
            ("test", module.test_dataloader()),
        ):
            with self.subTest(role=role):
                context, targets, static = next(iter(loader))
                values = torch.stack(
                    [self.case.trajectory(role, index)[0] for index in range(2)]
                )
                self.assertEqual(len(loader.dataset), 2)
                torch.testing.assert_close(context, values[:, :2])
                torch.testing.assert_close(targets, values[:, 2:])
                self.assertEqual(tuple(static.shape), (2, 2, 3, 1))

    def test_windowed_campaign_preserves_native_files(self):
        """This test aims to verify that windowed optimization leaves the raw collection unchanged.

        Test ID: WW09
        Given: Exact native file bytes captured before actual sliding-window FNO training.
        When: Compare the HDF5 collection after fitting, test evaluation and source-backed batching.
        Expect: Every raw file remains byte-identical.
        Why: Window creation must select views rather than rewrite or preprocess native files in place.
        """
        self.assertEqual(raw_bytes(self.root), self.native_bytes)


class GeneratedWindowWorkflowTests(unittest.TestCase):
    def test_generated_source_module_uses_windows_and_keeps_fixed_holdouts(self):
        """This test aims to verify that generated experiments share the sliding-window strategy.

        Test ID: WW10
        Given: Two generated training trajectories with three frames, history one and rollout one.
        When: Build and iterate the eager SourceCase Lightning data module.
        Expect: Four training windows preserve every consecutive frame pair and test stays two samples.
        Why: Native-source integration must not leave generated experiments on a different training policy.
        """
        with tempfile.TemporaryDirectory(
            prefix="generated-window-workflow-"
        ) as temporary:
            case = source_case(Path(temporary))
            module = prepared_data_module(
                TrajectoryData(
                    case,
                    batch_size=4,
                    workers=0,
                    seed=17,
                    rollout_steps=1,
                    window_stride=1,
                )
            )
            context, targets = next(iter(module.train_dataloader()))
            expected = []
            for values in case.eager.train.trajectories:
                for start in (0, 1):
                    expected.append(
                        (values[start : start + 1], values[start + 1 : start + 2])
                    )
            remaining = list(range(len(expected)))
            for actual_context, actual_targets in zip(context, targets):
                matches = [
                    index
                    for index in remaining
                    if torch.equal(actual_context, expected[index][0])
                ]
                self.assertEqual(len(matches), 1)
                index = matches[0]
                torch.testing.assert_close(
                    actual_targets, expected[index][1], rtol=0, atol=0
                )
                remaining.remove(index)
            self.assertEqual(remaining, [])
            self.assertEqual(len(module.train_dataloader().dataset), 4)
            test_context, test_targets = next(iter(module.test_dataloader()))
            torch.testing.assert_close(
                test_context, case.eager.test.trajectories[:, :1]
            )
            torch.testing.assert_close(
                test_targets, case.eager.test.trajectories[:, 1:]
            )


class DistributedWindowWorkflowTests(unittest.TestCase):
    def test_two_rank_training_consumes_every_window_and_advances_sampler_epochs(self):
        """This test aims to verify that two Lightning ranks train exact epoch-aware window shards.

        Test ID: WW11
        Given: Three five-frame trajectories, history one, rollout one, two CPU ranks and batch four.
        When: Train a scalar model for two epochs while recording actual consumed windows on both ranks.
        Expect: Each epoch consumes all twelve windows once, sampler epochs advance and both ranks take four updates.
        Why: Window sharding must use sample counts, preserve partial batches and follow Lightning's epoch control.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        with tempfile.TemporaryDirectory(
            prefix="distributed-window-workflow-"
        ) as temporary:
            path = Path(temporary) / "rank-windows.json"
            run = trainer(
                devices=2,
                strategy="ddp_fork",
                max_epochs=2,
                callbacks=[RecordDistributedWindows(path)],
            )
            run.fit(
                RolloutTraining(ScaleModel(), loss="mse", checkpoint_steps=False),
                datamodule=TrajectoryData(
                    distributed_window_case(),
                    batch_size=4,
                    workers=0,
                    seed=17,
                    rollout_steps=1,
                    window_stride=1,
                ),
            )
            observed = json.loads(path.read_text())
        expected = [
            100 * trajectory + start for trajectory in (1, 2, 3) for start in range(4)
        ]
        self.assertEqual(len(observed["epochs"]), 2)
        for number, epoch in enumerate(observed["epochs"]):
            with self.subTest(epoch=number):
                self.assertEqual([len(samples) for samples in epoch["samples"]], [6, 6])
                self.assertCountEqual(
                    epoch["samples"][0] + epoch["samples"][1], expected
                )
                self.assertTrue(
                    set(epoch["samples"][0]).isdisjoint(epoch["samples"][1])
                )
                self.assertEqual(epoch["sampler_epochs"], [number, number])
                self.assertEqual(epoch["optimizer_steps"], [2 * (number + 1)] * 2)
        self.assertNotEqual(
            observed["epochs"][0]["samples"], observed["epochs"][1]["samples"]
        )
        self.assertAlmostEqual(observed["weights"][0], observed["weights"][1], places=7)


if __name__ == "__main__":
    unittest.main()
