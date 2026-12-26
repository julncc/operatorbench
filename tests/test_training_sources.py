"""Check Lightning data-module dispatch with real generated and Well sources."""

from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from operatorbench.data.case_data import load_source_case
from operatorbench.data.batches import make_loaders
from operatorbench.data.data_config import parse_case_config
from operatorbench.training.rollout_training import TrajectoryData
from operatorbench.data.trajectories import TrajectoryDataset
from operatorbench.experiments.run_data import _check_batches, _data_module

from test_trajectories import h5py, write_well_fixture


def source_case(root, *, well=False):
    """Load small real records with separate raw and artifact directories."""
    if well:
        for split, offset in (("train", 0), ("valid", 10000), ("test", 20000)):
            write_well_fixture(
                root / "raw" / "data" / split / "tiny.h5",
                dataset_name="turbulent_radiative_layer_2D",
                offset=offset,
            )
        source = {
            "kind": "external",
            "provider": "the_well",
            "source_id": "well",
            "dataset_id": "tiny-release",
            "dataset_name": "turbulent_radiative_layer_2D",
            "data_path": str(root / "raw"),
        }
        split = {"policy": "official"}
        fields = ["density"]
    else:
        source = {
            "kind": "generated",
            "provider": "datum",
            "source_id": "diffusion",
            "problem": "controlled_diffusion",
            "n_records": 6,
            "generation_seed": 31,
            "parameters": {"N": 8, "T": 3, "dt": 0.01, "ic_max_mode": 2},
        }
        split = {"policy": "group_kfold", "n_splits": 3, "seed": 43}
        fields = ["state"]
    spec = parse_case_config(
        {
            "name": "tiny",
            "artifact_path": str(root / "artifacts"),
            "source": source,
            "split": split,
            "folds": [0],
            "task": {"fields": fields, "history": 1, "frames": 3},
        }
    )
    return load_source_case(spec, 0)


def data_module(case, **options):
    module = TrajectoryData(case, batch_size=2, workers=0, seed=17, **options)
    module.trainer = SimpleNamespace(world_size=1, global_rank=0)
    return module


class TrainingSourceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_direct_eager_case_keeps_validation_values(self):
        """This test aims to verify that TrajectoryData still accepts eager CaseData.

        Test ID: TS01
        Given: Six real generated diffusion trajectories in three fixed roles.
        When: Set up Lightning data using the eager CaseData directly.
        Expect: Validation context and targets equal the original ordered tensors.
        Why: Generated experiments must retain their existing eager batching path.
        """
        case = source_case(self.root).eager
        module = data_module(case)
        module.setup("fit")
        context, targets = next(iter(module.val_dataloader()))
        torch.testing.assert_close(context, case.val.trajectories[:, :1])
        torch.testing.assert_close(targets, case.val.trajectories[:, 1:])

    def test_generated_source_case_uses_eager_roles(self):
        """This test aims to verify that TrajectoryData unwraps generated SourceCase data.

        Test ID: TS02
        Given: A generated SourceCase containing saved diffusion trajectories.
        When: Set up and iterate its test loader.
        Expect: Test tensors equal the SourceCase eager test role in order.
        Why: Source-independent orchestration must preserve generated values and membership.
        """
        case = source_case(self.root)
        module = data_module(case)
        module.setup("test")
        context, targets = next(iter(module.test_dataloader()))
        torch.testing.assert_close(context, case.eager.test.trajectories[:, :1])
        torch.testing.assert_close(targets, case.eager.test.trajectories[:, 1:])

    @unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
    def test_well_source_case_preserves_native_validation_values(self):
        """This test aims to verify that TrajectoryData batches official Well validation data.

        Test ID: TS03
        Given: Two rectangular native valid trajectories with sample and time offsets.
        When: Iterate the validation loader for a Well SourceCase.
        Expect: Shape is batch,time,x,y,channel and values retain sample and time order.
        Why: Lazy integration must not transpose spatial axes or resplit native validation.
        """
        case = source_case(self.root, well=True)
        module = data_module(case)
        module.setup("fit")
        context, targets = next(iter(module.val_dataloader()))
        self.assertEqual(tuple(context.shape), (2, 1, 2, 3, 1))
        self.assertEqual(tuple(targets.shape), (2, 2, 2, 3, 1))
        torch.testing.assert_close(
            context[:, 0, 0, 0, 0], torch.tensor([10000.0, 11000.0])
        )
        torch.testing.assert_close(
            targets[:, 0, 0, 0, 0], torch.tensor([10100.0, 11100.0])
        )

    @unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
    def test_lazy_setup_does_not_read_trajectories(self):
        """This test aims to verify that TrajectoryData setup does not read lazy records.

        Test ID: TS04
        Given: A Well SourceCase whose layout and membership are already declared.
        When: Set up loaders while trajectory access deliberately raises AssertionError.
        Expect: Setup succeeds and creates loaders without invoking trajectory access.
        Why: Loader construction must not scan or eagerly materialize the collection.
        """
        case = source_case(self.root, well=True)
        module = data_module(case)
        with patch.object(
            TrajectoryDataset, "__getitem__", side_effect=AssertionError("read")
        ):
            module.setup("fit")
        self.assertEqual(len(module.val_dataloader().dataset), 2)

    def test_execution_controls_reach_eager_batch_builder(self):
        """This test aims to verify that TrajectoryData forwards eager loader controls.

        Test ID: TS05
        Given: Explicit loader execution settings, one-step rollouts and stride two.
        When: Set up a generated SourceCase with a captured batch-builder call.
        Expect: Execution controls, window policy and Lightning rank reach make_loaders unchanged.
        Why: Data-module defaults must not override requested execution or sharding settings.
        """
        case = source_case(self.root)
        module = TrajectoryData(
            case,
            batch_size=2,
            workers=2,
            seed=17,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=3,
            multiprocessing_context="spawn",
            rollout_steps=1,
            window_stride=2,
        )
        module.trainer = SimpleNamespace(world_size=2, global_rank=1)
        with patch("operatorbench.training.rollout_training.make_loaders") as builder:
            module.setup("fit")
        builder.assert_called_once_with(
            case.eager,
            batch_size=2,
            workers=2,
            seed=17,
            world_size=2,
            rank=1,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=3,
            multiprocessing_context="spawn",
            rollout_steps=1,
            window_stride=2,
        )

    @unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
    def test_execution_controls_reach_lazy_batch_builder(self):
        """This test aims to verify that TrajectoryData forwards lazy loader controls.

        Test ID: TS06
        Given: A Well SourceCase, explicit loader controls, one-step rollouts and stride two.
        When: Set up the data module with a captured lazy batch-builder call.
        Expect: Its exact role objects, layout and controls reach make_trajectory_loaders.
        Why: Lazy loading must preserve both declared membership and execution choices.
        """
        case = source_case(self.root, well=True)
        module = TrajectoryData(
            case,
            batch_size=2,
            workers=2,
            seed=17,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=2,
            multiprocessing_context="spawn",
            rollout_steps=1,
            window_stride=2,
        )
        module.trainer = SimpleNamespace(world_size=2, global_rank=1)
        with patch(
            "operatorbench.training.rollout_training.make_trajectory_loaders"
        ) as builder:
            module.setup("fit")
        builder.assert_called_once_with(
            train=case.train,
            val=case.val,
            test=case.test,
            layout=case.layout,
            batch_size=2,
            workers=2,
            seed=17,
            world_size=2,
            rank=1,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=2,
            multiprocessing_context="spawn",
            rollout_steps=1,
            window_stride=2,
        )

    def window_settings(self):
        """Supply only the resolved settings needed for loader orchestration."""
        return {
            "training": {"batch_size": 2, "rollout_steps": 1, "window_stride": 2},
            "execution": {
                "workers": 0,
                "devices": 1,
                "pin_memory": False,
                "persistent_workers": None,
                "prefetch_factor": 1,
                "multiprocessing_context": None,
            },
            "run": {"seed": 17},
            "pretraining": {"enabled": False},
        }

    def test_joint_worker_receives_training_window_policy(self):
        """This test aims to verify that joint worker setup retains configured windows.

        Test ID: TS07
        Given: A generated source and resolved rollout length one with stride two.
        When: Build its joint data module through the experiment worker helper.
        Expect: TrajectoryData retains both window controls unchanged.
        Why: Configured windows must reach worker batching instead of reverting to full rollouts.
        """
        module = _data_module(
            self.window_settings(), source_case(self.root), pretraining=False
        )
        self.assertEqual(module.rollout_steps, 1)
        self.assertEqual(module.window_stride, 2)

    def test_pretraining_does_not_receive_joint_window_policy(self):
        """This test aims to verify that transport pretraining keeps its separate pairing policy.

        Test ID: TS08
        Given: A generated source and settings containing joint rollout controls.
        When: Build the pretraining data module through the experiment worker helper.
        Expect: Its constructor receives the source case and all execution controls, without joint windows.
        Why: One-step pretraining must share source loading while retaining its own pairing policy.
        """
        case = source_case(self.root)
        with patch("operatorbench.experiments.run_data.PretrainingData") as constructor:
            _data_module(self.window_settings(), case, pretraining=True)
        constructor.assert_called_once_with(
            case,
            batch_size=2,
            workers=0,
            seed=17,
            pin_memory=False,
            persistent_workers=None,
            prefetch_factor=1,
            multiprocessing_context=None,
        )

    def test_eager_preflight_receives_training_window_policy(self):
        """This test aims to verify that eager preflight uses the worker training windows.

        Test ID: TS09
        Given: A generated source and one-step windows with stride two.
        When: Check batching before starting a worker with a captured eager builder.
        Expect: The builder receives rollout_steps one and window_stride two.
        Why: Preflight coverage checks must describe the batches actually used by training.
        """
        with patch("operatorbench.experiments.run_data.make_loaders") as builder:
            _check_batches(self.window_settings(), source_case(self.root))
        self.assertEqual(builder.call_args.kwargs["rollout_steps"], 1)
        self.assertEqual(builder.call_args.kwargs["window_stride"], 2)

    @unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
    def test_lazy_preflight_receives_training_window_policy(self):
        """This test aims to verify that lazy preflight uses the worker training windows.

        Test ID: TS10
        Given: An official Well source and one-step windows with stride two.
        When: Check batching before starting a worker with a captured lazy builder.
        Expect: The builder receives rollout_steps one and window_stride two.
        Why: Lazy source coverage must be validated with the requested training horizon.
        """
        with patch(
            "operatorbench.experiments.run_data.make_trajectory_loaders"
        ) as builder:
            _check_batches(self.window_settings(), source_case(self.root, well=True))
        self.assertEqual(builder.call_args.kwargs["rollout_steps"], 1)
        self.assertEqual(builder.call_args.kwargs["window_stride"], 2)

    def test_pretraining_preflight_accepts_padding_with_its_one_step_windows(self):
        """This test aims to verify that preflight uses the padded one-step transport loader.

        Test ID: TS11
        Given: One four-frame training trajectory, history one, two devices and joint horizon two.
        When: Preflight a case with two validation/test trajectories and pretraining enabled.
        Expect: Joint settings build first, followed by the accepted one-step, stride-one loader.
        Why: An uneven transport window count must use padding and its own forecast policy.
        """
        case = source_case(self.root)
        eager = case.eager
        roles = {}
        for name in ("train", "val", "test"):
            role = getattr(eager, name)
            values = torch.cat((role.trajectories, role.trajectories[:, -1:]), dim=1)
            if name == "train":
                role = replace(
                    role,
                    trajectories=values[:1],
                    record_ids=role.record_ids[:1],
                    group_ids=role.group_ids[:1],
                    source_ids=role.source_ids[:1],
                )
            else:
                role = replace(role, trajectories=values)
            roles[name] = role
        case = replace(case, eager=replace(eager, **roles))
        settings = self.window_settings()
        settings["training"].update(rollout_steps=2, window_stride=1)
        settings["execution"]["devices"] = 2
        settings["pretraining"]["enabled"] = True
        with patch(
            "operatorbench.experiments.run_data.make_loaders", wraps=make_loaders
        ) as builder:
            _check_batches(settings, case)
        self.assertEqual(len(builder.call_args_list), 2)
        joint, pretrain = (call.kwargs for call in builder.call_args_list)
        self.assertEqual((joint["rollout_steps"], joint["window_stride"]), (2, 1))
        self.assertEqual((pretrain["rollout_steps"], pretrain["window_stride"]), (1, 1))

    @unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
    def test_well_pretraining_dispatch_retains_lazy_source_and_loading_controls(self):
        """This test aims to verify that pretraining workers receive their lazy Well source.

        Test ID: TS12
        Given: A native source and enabled pin-memory loading with zero workers.
        When: Build its transport pretraining data module.
        Expect: The source case and pin-memory setting are retained with one-step, stride-one windows.
        Why: Well data must use the same pretraining entry point without eager collection loading.
        """
        case = source_case(self.root, well=True)
        settings = self.window_settings()
        settings["execution"].update(pin_memory=True, prefetch_factor=3)
        module = _data_module(settings, case, pretraining=True)
        self.assertIs(module.case, case)
        module.trainer = SimpleNamespace(world_size=1, global_rank=0)
        module.setup("fit")
        loader = module.train_dataloader()
        self.assertTrue(loader.pin_memory)
        self.assertEqual(loader.dataset.rollout_steps, 1)
        self.assertEqual(loader.dataset.starts, range(2))


if __name__ == "__main__":
    unittest.main()
