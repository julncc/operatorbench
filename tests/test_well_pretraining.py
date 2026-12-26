"""Exercise native lazy transport windows and the complete LSNO stage handoff."""

import json
from io import BytesIO
import math
import os
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from PIL import Image

from datum.config import WellSourceConfig
from datum.sources.well import WellCollection
from operatorbench.data.case_data import load_source_case
from operatorbench.data.data_config import (
    CaseConfig,
    ForecastConfig,
    OfficialSplitConfig,
)
from operatorbench.data.normalization import fit_trajectory_max_abs
from operatorbench.experiments import execution
from operatorbench.models import LSNO
from operatorbench.training.losses import rollout_loss
from operatorbench.training.rollout import rollout
from operatorbench.training.rollout_training import (
    RolloutTraining,
    TrajectoryData,
    make_trainer,
)
from operatorbench.training.transport_pretraining import (
    PretrainingData,
    TransportPretraining,
    make_pretrainer,
)

DATASETS = ("turbulent_radiative_layer_2D", "helmholtz_staircase")


def write_native(path, dataset, offset, count=2):
    """Write five native frames with translated patterns on an asymmetric 8-by-6 grid."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sample = np.arange(count, dtype=np.float32)[:, None, None, None]
    time = np.arange(5, dtype=np.float32)[None, :, None, None]
    x = np.arange(8, dtype=np.float32)[None, None, :, None]
    y = np.arange(6, dtype=np.float32)[None, None, None, :]
    values = (
        2
        + offset
        + sample * 2
        + time * 0.1
        + 0.4 * np.sin(2 * np.pi * (x - 0.3 * time) / 8)
        + 0.3 * np.cos(2 * np.pi * (y + 0.1 * time) / 6)
        + 0.03 * x * y
    ).astype(np.float32)
    acoustic = dataset == "helmholtz_staircase"
    mask = np.ones((8, 6), dtype=bool)
    mask[:2, :2] = False
    if acoustic:
        values[:, :, :2, :2] = np.nan
        scalar_fields = {"pressure_re": values, "pressure_im": -2 * values}
    else:
        scalar_fields = {"density": values, "pressure": 2 * values + 0.5}
    with h5py.File(path, "w") as handle:
        handle.attrs.update(
            dataset_name=dataset,
            n_spatial_dims=2,
            n_trajectories=count,
            grid_type="cartesian",
        )
        dimensions = handle.create_group("dimensions")
        dimensions.attrs["spatial_dims"] = ["x", "y"]
        for name, coordinates in (
            ("time", np.arange(5, dtype=np.float64)),
            ("x", np.arange(8, dtype=np.float64)),
            ("y", np.arange(6, dtype=np.float64)),
        ):
            dimension = dimensions.create_dataset(name, data=coordinates)
            dimension.attrs["sample_varying"] = False
        for name in ("t0_fields", "t1_fields", "t2_fields", "scalars"):
            group = handle.create_group(name)
            group.attrs["field_names"] = np.asarray([], dtype=h5py.string_dtype())
        scalar_group = handle["t0_fields"]
        scalar_group.attrs["field_names"] = [
            *scalar_fields,
            *(["mask"] if acoustic else []),
        ]
        for name, field_values in scalar_fields.items():
            field = scalar_group.create_dataset(name, data=field_values)
            field.attrs.update(
                sample_varying=True, time_varying=True, dim_varying=[True, True]
            )
        if acoustic:
            field = scalar_group.create_dataset("mask", data=mask)
            field.attrs.update(
                sample_varying=False, time_varying=False, dim_varying=[True, True]
            )
        else:
            vectors = handle["t1_fields"]
            vectors.attrs["field_names"] = ["velocity"]
            field = vectors.create_dataset(
                "velocity", data=np.stack((0.1 * values, -0.3 * values), axis=-1)
            )
            field.attrs.update(
                sample_varying=True, time_varying=True, dim_varying=[True, True]
            )
        handle.create_group("boundary_conditions")


def native_case(root, dataset, *, count=2):
    """Keep authoritative train/valid/test files separate from all experiment outputs."""
    for role, offset in (("train", 0), ("valid", 100), ("test", 1000)):
        write_native(root / "raw" / "data" / role / "tiny.h5", dataset, offset, count)
    acoustic = dataset == "helmholtz_staircase"
    spec = CaseConfig(
        name=dataset,
        artifact_path=root / "artifacts",
        source=WellSourceConfig(
            source_id="well-pretraining",
            dataset_id="native-fixture",
            dataset_name=dataset,
            data_path=root / "raw",
            nonfinite_policy="nan_to_num",
        ),
        split=OfficialSplitConfig(),
        folds=[0],
        task=ForecastConfig(
            fields=(
                ["pressure_re", "pressure_im"]
                if acoustic
                else ["density", "pressure", "velocity"]
            ),
            static_fields=["mask"] if acoustic else [],
            history=2,
            frames=5,
        ),
    )
    return load_source_case(spec, 0)


def model_parameters(case):
    """Use the real rectangular LSNO with a small frozen core and trainable warp."""
    return dict(
        history=2,
        channels_per_frame=case.layout.shape[-1],
        grid_size=[8, 6],
        static_channels=len(case.layout.static_channels),
        shears=[],
        core_width=2,
        core_layers=1,
        warp_flows=1,
        warp_width=2,
        warp_modes=2,
        warp_layers=1,
        warp_sigma=0.5,
        warp_steps=1,
        warp_scale=1.0,
    )


def make_data(case, *, world_size=1, rank=0, batch_size=2):
    data = PretrainingData(case, batch_size=batch_size, workers=0, seed=17)
    data.trainer = SimpleNamespace(world_size=world_size, global_rank=rank)
    data.setup("fit")
    return data


def run_config(root, case):
    """Write an actual one-epoch transport and one-epoch joint LSNO experiment."""
    config = {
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
        "model": {"model": "lsno", "parameters": model_parameters(case)},
        "training": {
            "loss": "mse",
            "normalization": "max_abs",
            "epochs": 1,
            "batch_size": 3,
            "rollout_steps": 2,
            "window_stride": 2,
            "checkpoint_steps": False,
            "scheduler_step": 1,
        },
        "pretraining": {"enabled": True, "epochs": 1, "learning_rate": 0.001},
        "execution": {
            "accelerator": "cpu",
            "devices": 1,
            "strategy": "auto",
            "workers": 0,
        },
        "run": {"name": "native-pretrained", "seed": 17, "test_checkpoint": "last"},
    }
    path = root / "campaign.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


class NativePretrainingWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="well-pretrain-windows-")
        cls.addClassCleanup(temporary.cleanup)
        cls.cases = {
            dataset: native_case(Path(temporary.name) / dataset, dataset)
            for dataset in DATASETS
        }
        torch.set_num_threads(1)

    def test_lazy_setup_does_not_read_any_native_trajectory(self):
        """This test aims to verify that PretrainingData setup uses only source metadata.

        Test ID: WPT01
        Given: Both native Well datasets with declared layouts and official roles.
        When: Set up transport loaders while native trajectory reads deliberately fail.
        Expect: Six one-step windows are declared without reading any source values.
        Why: Setting up pretraining must not eagerly load an entire external collection.
        """
        for dataset, case in self.cases.items():
            with (
                self.subTest(dataset=dataset),
                patch.object(
                    WellCollection,
                    "read",
                    side_effect=AssertionError("unexpected native read"),
                ),
            ):
                case = load_source_case(case.spec, 0, expected=case.snapshot)
                self.assertEqual(len(make_data(case).loader.dataset), 6)

    def test_every_native_training_start_has_one_teacher_forced_target(self):
        """This test aims to verify that native pretraining covers every valid one-step start.

        Test ID: WPT02
        Given: Two five-frame train trajectories with two observed frames.
        When: Read all six indexed transport windows for each dataset.
        Expect: Starts zero, one and two each preserve exact history, next frame and optional mask.
        Why: Pretraining must retain all teacher-forced starts independently of joint rollout settings.
        """
        for dataset, case in self.cases.items():
            windows = make_data(case).loader.dataset
            for index in range(6):
                trajectory, start = divmod(index, 3)
                values, static = case.trajectory("train", trajectory)
                sample = windows[index]
                with self.subTest(dataset=dataset, index=index):
                    torch.testing.assert_close(
                        sample[0], values[start : start + 2], rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        sample[1], values[start + 2 : start + 3], rtol=0, atol=0
                    )
                    self.assertEqual(len(sample), 2 if static is None else 3)
                    if static is not None:
                        torch.testing.assert_close(sample[2], static, rtol=0, atol=0)

    def test_epoch_reads_only_training_records_with_one_cached_read_per_trajectory(
        self,
    ):
        """This test aims to verify that lazy transport epochs reuse only training reads.

        Test ID: WPT03
        Given: Distinct native train, valid and test identities and three starts per trajectory.
        When: Iterate a whole two-sample transport epoch while recording native reads.
        Expect: Each train identity is read once and no held-out identity is accessed.
        Why: Training-only membership and trajectory-block caching prevent leakage and repeated HDF5 scans.
        """
        original = WellCollection.read
        for dataset, case in self.cases.items():
            reads = []

            def observe(collection, identity):
                reads.append(identity)
                return original(collection, identity)

            with (
                self.subTest(dataset=dataset),
                patch.object(WellCollection, "read", observe),
            ):
                case = load_source_case(case.spec, 0, expected=case.snapshot)
                list(make_data(case).loader)
            self.assertCountEqual(
                reads, [ref.record_id for ref in case.membership.train]
            )

    def test_scaling_preserves_mask_and_matches_dynamic_only_one_step_objective(self):
        """This test aims to verify that pretraining scales dynamic values and leaves geometry physical.

        Test ID: WPT04
        Given: Native pressure and mask, with a scale fitted only on training dynamic channels.
        When: Evaluate a real LSNO transport step and observe its actual model input.
        Expect: History and target use their saved scales, while the appended mask remains binary.
        Why: Normalizing or scoring static geometry changes the proposed transport objective.
        """
        case = self.cases[DATASETS[1]]
        original = WellCollection.read
        reads = []

        def observe(collection, identity):
            reads.append(identity)
            return original(collection, identity)

        with patch.object(WellCollection, "read", observe):
            case = load_source_case(case.spec, 0, expected=case.snapshot)
            scale = fit_trajectory_max_abs(
                case.train, membership=case.membership, layout=case.layout
            )
        self.assertCountEqual(reads, [ref.record_id for ref in case.membership.train])
        self.assertEqual(scale.numel(), 2)
        self.assertLess(scale.max().item(), 20)
        batch = next(iter(make_data(case).loader))
        context, target, static = batch
        module = TransportPretraining(
            LSNO(**model_parameters(case)), loss="mse", normalization_scale=scale
        )
        captured = []
        handle = module.model.register_forward_pre_hook(
            lambda model, inputs: captured.append(inputs[0].detach().clone())
        )
        try:
            with patch.object(module, "log_dict"):
                actual = module.training_step(batch, 0)
        finally:
            handle.remove()
        expected_dynamic = (context / scale).permute(0, 1, 4, 2, 3).reshape(2, 4, 8, 6)
        torch.testing.assert_close(captured[0][:, :4], expected_dynamic, rtol=0, atol=0)
        torch.testing.assert_close(
            captured[0][:, 4:], static.permute(0, 3, 1, 2), rtol=0, atol=0
        )
        reference = rollout(module.model, context / scale, 1, static_fields=static)
        expected = rollout_loss(reference, target / scale, "mse").total
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_uneven_lazy_windows_pad_distributed_ranks(self):
        """This test aims to verify that distributed native pretraining pads its one-step population.

        Test ID: WPT05
        Given: Six one-step training windows distributed across four ranks.
        When: Combine every rank's seeded transport sampler.
        Expect: Eight assignments cover all six real windows, with two explicit training repeats.
        Why: The transport stage must accept the same nondivisible populations as joint training.
        """
        for dataset, case in self.cases.items():
            assignments = []
            for rank in range(4):
                local = list(make_data(case, world_size=4, rank=rank).loader.sampler)
                self.assertEqual(len(local), 2)
                assignments.extend(local)
            with self.subTest(dataset=dataset):
                self.assertEqual(len(assignments), 8)
                self.assertEqual(set(assignments), set(range(6)))


class NativePretrainingRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="well-pretrain-runner-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.runs = {}
        environment = patch.dict(
            os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        )
        environment.start()
        cls.addClassCleanup(environment.stop)
        for dataset in DATASETS:
            root = cls.root / dataset
            case = native_case(root, dataset)
            path = run_config(root, case)
            before = {
                str(item.relative_to(root / "raw")): item.read_bytes()
                for item in (root / "raw").rglob("*.h5")
            }
            launch = execution._launch
            if dataset == DATASETS[1]:

                def interrupt_fit(directory, stage, **options):
                    if stage == "fit":
                        plot = directory / "plots" / "pretraining.png"
                        cls.pretraining_plot_before_joint = (
                            plot.read_bytes() if plot.is_file() else None
                        )
                        raise RuntimeError(
                            "intentional stop after transport checkpoint"
                        )
                    return launch(directory, stage, **options)

                try:
                    with patch.object(execution, "_launch", side_effect=interrupt_fit):
                        execution.run_experiment(path, 0)
                except RuntimeError as error:
                    if str(error) != "intentional stop after transport checkpoint":
                        raise
                else:
                    raise AssertionError("the deliberate interruption did not occur")
                directory = case.path / "runs" / "native-pretrained"
                saved = {
                    name: (directory / name).read_bytes()
                    for name in (
                        "data.json",
                        "normalization.json",
                        "pretraining/checkpoints/last.ckpt",
                    )
                }
                stages = []

                def record_stage(directory, stage, **options):
                    stages.append(stage)
                    return launch(directory, stage, **options)

                with (
                    patch.object(
                        execution,
                        "_fit_normalization",
                        side_effect=AssertionError("unexpected scale refit"),
                    ),
                    patch.object(execution, "_launch", side_effect=record_stage),
                ):
                    directory = execution.run_experiment(path, 0, resume=True)
                cls.resume_before = saved
                cls.resume_stages = stages
            else:
                directory = execution.run_experiment(path, 0)
            cls.runs[dataset] = (root, case, directory, before)

    def test_actual_native_runner_completes_transport_joint_and_test_stages(self):
        """This test aims to verify that the actual runner connects Well transport to joint evaluation.

        Test ID: WPT06
        Given: Both native rectangular datasets and one real CPU epoch per training stage.
        When: Run transport pretraining, restore its checkpoint, train jointly and test separately.
        Expect: Both stage checkpoints, completed statuses and finite full-test relative errors.
        Why: Loader-only checks cannot establish that the source guard and stage orchestration are fixed.
        """
        for dataset, (_, _, directory, _) in self.runs.items():
            with self.subTest(dataset=dataset):
                for stage in (directory, directory / "pretraining"):
                    self.assertTrue((stage / "checkpoints" / "last.ckpt").is_file())
                    self.assertEqual(
                        json.loads((stage / "run.json").read_text())["status"],
                        "completed",
                    )
                metrics = json.loads((directory / "result.json").read_text())["test"]
                self.assertTrue(math.isfinite(metrics["test/relative_l2_full"]))

    def test_native_transport_checkpoint_freezes_core_while_learning_warp(self):
        """This test aims to verify that native transport training preserves the frozen shearlet core.

        Test ID: WPT07
        Given: The runner's seed-17 LSNO initialization for each native dataset.
        When: Compare its parameters with the actual completed transport checkpoint.
        Expect: Every core parameter is unchanged, and at least one warp parameter has learned.
        Why: Integrating external data must preserve the scientific separation of transport pretraining.
        """
        for dataset, (_, case, directory, _) in self.runs.items():
            torch.manual_seed(17)
            initial = LSNO(**model_parameters(case))
            saved = torch.load(
                directory / "pretraining" / "checkpoints" / "last.ckpt",
                map_location="cpu",
                weights_only=True,
            )["state_dict"]
            with self.subTest(dataset=dataset):
                for name, value in initial.core.state_dict().items():
                    torch.testing.assert_close(
                        saved[f"model.core.{name}"], value, rtol=0, atol=0
                    )
                self.assertTrue(
                    any(
                        not torch.equal(saved[f"model.warp.{name}"], value)
                        for name, value in initial.warp.state_dict().items()
                    )
                )

    def test_joint_training_changes_core_after_native_transport_handoff(self):
        """This test aims to verify that the native transport checkpoint restores core optimization.

        Test ID: WPT08
        Given: Actual transport and joint checkpoints from both native datasets.
        When: Compare trainable core parameters across the stage handoff.
        Expect: At least one core parameter changes during joint training for each dataset.
        Why: Frozen transport-only state must not accidentally persist into the joint optimizer.
        """
        for dataset, (_, _, directory, _) in self.runs.items():
            pre = torch.load(
                directory / "pretraining" / "checkpoints" / "last.ckpt",
                map_location="cpu",
                weights_only=True,
            )["state_dict"]
            joint = torch.load(
                directory / "checkpoints" / "last.ckpt",
                map_location="cpu",
                weights_only=True,
            )["state_dict"]
            names = [name for name in pre if name.startswith("model.core.")]
            with self.subTest(dataset=dataset):
                self.assertTrue(
                    any(not torch.equal(pre[name], joint[name]) for name in names)
                )

    def test_stages_reuse_training_only_scales_and_exact_official_membership(self):
        """This test aims to verify that both native training stages share saved train-only scales.

        Test ID: WPT09
        Given: Native held-out amplitudes at least 100 larger than training amplitudes.
        When: Inspect stage checkpoint buffers, saved normalization and source membership.
        Expect: Training-only scales agree in both checkpoints and saved roles exactly match the source.
        Why: Enabling transport pretraining must not refit on held-out fields or invent new folds.
        """
        for dataset, (_, case, directory, _) in self.runs.items():
            saved = json.loads((directory / "normalization.json").read_text())
            snapshot = json.loads((directory / "data.json").read_text())
            expected = fit_trajectory_max_abs(
                case.train, membership=case.membership, layout=case.layout
            )
            with self.subTest(dataset=dataset):
                self.assertEqual(snapshot, case.snapshot)
                self.assertEqual(snapshot["split"], {"policy": "official"})
                self.assertEqual(saved["training"], snapshot["membership"]["train"])
                self.assertEqual(saved["scale"], expected.tolist())
                for stage in (directory, directory / "pretraining"):
                    state = torch.load(
                        stage / "checkpoints" / "last.ckpt",
                        map_location="cpu",
                        weights_only=True,
                    )["state_dict"]
                    torch.testing.assert_close(
                        state["normalization_scale"], expected, rtol=0, atol=0
                    )

    def test_resume_reuses_completed_transport_without_refitting_or_rewriting_inputs(
        self,
    ):
        """This test aims to verify that native resume continues from the saved transport stage.

        Test ID: WPT10
        Given: A Helmholtz run interrupted after its transport checkpoint was completed.
        When: Resume with normalization refitting deliberately forbidden.
        Expect: Only fit and test workers launch; membership, normalization and transport bytes stay identical.
        Why: Resuming must retain the exact source declaration and learned transport initialization.
        """
        directory = self.runs[DATASETS[1]][2]
        self.assertEqual(self.resume_stages, ["fit", "test"])
        self.assertEqual(
            {name: (directory / name).read_bytes() for name in self.resume_before},
            self.resume_before,
        )

    def test_complete_native_transport_pipeline_preserves_raw_file_bytes(self):
        """This test aims to verify that Well pretraining never modifies the external collection.

        Test ID: WPT11
        Given: Exact native HDF5 file names and bytes before either training stage.
        When: Complete transport pretraining, joint training and checkpoint test evaluation.
        Expect: Every original raw file remains byte-identical for both datasets.
        Why: Source normalization and checkpoint state belong to experiment outputs, not native data files.
        """
        for dataset, (root, _, _, before) in self.runs.items():
            current = {
                str(item.relative_to(root / "raw")): item.read_bytes()
                for item in (root / "raw").rglob("*.h5")
            }
            with self.subTest(dataset=dataset):
                self.assertEqual(current, before)

    def test_pretraining_plot_exists_before_joint_training_can_fail(self):
        """This test aims to verify that completed pretraining diagnostics survive a later joint-stage failure.

        Test ID: WPT13
        Given: Actual Helmholtz transport training and an intentional failure at joint-worker launch.
        When: Inspect the diagnostic image captured before that joint worker starts.
        Expect: A complete, nonblank PNG already exists from the real pretraining epoch logs.
        Why: A later training failure must not hide the diagnostics of a completed transport stage.
        """
        self.assertIsNotNone(self.pretraining_plot_before_joint)
        with Image.open(BytesIO(self.pretraining_plot_before_joint)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertGreater(np.ptp(np.asarray(image.convert("RGB"))), 0)

    def test_completed_native_runs_save_both_stage_figures(self):
        """This test aims to verify that actual native runs save distinct joint and transport loss figures.

        Test ID: WPT14
        Given: Completed one-epoch pretraining and joint fits for both native datasets, including resumed Helmholtz.
        When: Open each stage figure saved automatically in the model output directory.
        Expect: Both loss.png and pretraining.png decode as nonblank PNGs for every run.
        Why: Mocked metric histories cannot establish that real logger paths and automatic stage plotting agree.
        """
        for dataset, (_, _, directory, _) in self.runs.items():
            for name in ("loss.png", "pretraining.png"):
                with self.subTest(dataset=dataset, figure=name):
                    with Image.open(directory / "plots" / name) as image:
                        self.assertEqual(image.format, "PNG")
                        self.assertGreater(np.ptp(np.asarray(image.convert("RGB"))), 0)


class NativeDistributedPretrainingTests(unittest.TestCase):
    def test_two_rank_padded_lazy_transport_can_continue_to_joint_training(self):
        """This test aims to verify that padded native transport hands off through real two-rank training.

        Test ID: WPT12
        Given: One masked Helmholtz train trajectory yielding three one-step windows for two ranks.
        When: Fit real CPU DDP transport, restore core trainability and fit jointly with padded held-out roles.
        Expect: Transport changes the warp only, then joint training changes the core and logs finite validation.
        Why: Simulated sampler coverage cannot establish distributed synchronization or static-channel handoff.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        torch.set_num_threads(1)
        torch.manual_seed(52)
        with tempfile.TemporaryDirectory(prefix="well-pretrain-ddp-") as temporary:
            root = Path(temporary)
            case = native_case(root, DATASETS[1], count=1)
            scale = fit_trajectory_max_abs(
                case.train, membership=case.membership, layout=case.layout
            )
            model = LSNO(**model_parameters(case))
            core_before = [value.detach().clone() for value in model.core.parameters()]
            warp_before = [value.detach().clone() for value in model.warp.parameters()]
            module = TransportPretraining(model, loss="mse", normalization_scale=scale)
            pretrainer = make_pretrainer(
                output_dir=root / "pre",
                accelerator="cpu",
                devices=2,
                strategy="ddp_fork",
                pretrain_epochs=1,
            )
            pretrainer.fit(
                module,
                datamodule=PretrainingData(case, batch_size=1, workers=0, seed=17),
            )
            for current, before in zip(model.core.parameters(), core_before):
                torch.testing.assert_close(current, before, rtol=0, atol=0)
            self.assertTrue(
                any(
                    not torch.equal(current, before)
                    for current, before in zip(model.warp.parameters(), warp_before)
                )
            )
            joint = module.joint_model()
            self.assertFalse(joint.warp_only)
            self.assertTrue(
                all(value.requires_grad for value in joint.core.parameters())
            )
            trainer = make_trainer(
                output_dir=root / "joint",
                accelerator="cpu",
                devices=2,
                strategy="ddp_fork",
                max_epochs=1,
            )
            trainer.fit(
                RolloutTraining(
                    joint, loss="mse", normalization_scale=scale, checkpoint_steps=False
                ),
                datamodule=TrajectoryData(
                    case, batch_size=1, workers=0, seed=17, rollout_steps=1
                ),
            )
            self.assertTrue(
                any(
                    not torch.equal(current, before)
                    for current, before in zip(joint.core.parameters(), core_before)
                )
            )
            self.assertTrue(
                math.isfinite(trainer.callback_metrics["val/relative_l2_full"].item())
            )


if __name__ == "__main__":
    unittest.main()
