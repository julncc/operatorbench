"""Check Lightning data-module dispatch with real generated and Well sources."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from operatorbench.case_data import load_source_case
from operatorbench.data_config import parse_case_config
from operatorbench.training import TrajectoryData
from operatorbench.trajectories import TrajectoryDataset

from test_trajectories import h5py, write_well_fixture


def source_case(root, *, well=False):
    """Load small real records with separate raw and artifact directories."""
    if well:
        for split, offset in (("train", 0), ("valid", 10000), ("test", 20000)):
            write_well_fixture(
                root / "raw" / "data" / split / "tiny.h5",
                dataset_name="turbulent_radiative_layer_2D", offset=offset,
            )
        source = {
            "kind": "external", "provider": "the_well", "source_id": "well",
            "dataset_id": "tiny-release", "dataset_name": "turbulent_radiative_layer_2D",
            "data_path": str(root / "raw"),
        }
        split = {"policy": "official"}
        fields = ["density"]
    else:
        source = {
            "kind": "generated", "provider": "datum", "source_id": "diffusion",
            "problem": "controlled_diffusion", "n_records": 6, "generation_seed": 31,
            "parameters": {"N": 8, "T": 3, "dt": 0.01, "ic_max_mode": 2},
        }
        split = {"policy": "group_kfold", "n_splits": 3, "seed": 43}
        fields = ["state"]
    spec = parse_case_config({
        "name": "tiny", "artifact_path": str(root / "artifacts"),
        "source": source, "split": split, "folds": [0],
        "task": {"fields": fields, "history": 1, "frames": 3},
    })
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
        torch.testing.assert_close(context[:, 0, 0, 0, 0], torch.tensor([10000., 11000.]))
        torch.testing.assert_close(targets[:, 0, 0, 0, 0], torch.tensor([10100., 11100.]))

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
        with patch.object(TrajectoryDataset, "__getitem__", side_effect=AssertionError("read")):
            module.setup("fit")
        self.assertEqual(len(module.val_dataloader().dataset), 2)

    def test_execution_controls_reach_eager_batch_builder(self):
        """This test aims to verify that TrajectoryData forwards eager loader controls.

        Test ID: TS05
        Given: Explicit pinned memory, persistence, prefetch and worker-context settings.
        When: Set up a generated SourceCase with a captured batch-builder call.
        Expect: Every supplied control and Lightning rank reaches make_loaders unchanged.
        Why: Data-module defaults must not override requested execution or sharding settings.
        """
        case = source_case(self.root)
        module = TrajectoryData(
            case, batch_size=2, workers=2, seed=17, pin_memory=True,
            persistent_workers=False, prefetch_factor=3, multiprocessing_context="spawn",
        )
        module.trainer = SimpleNamespace(world_size=2, global_rank=1)
        with patch("operatorbench.training.make_loaders") as builder:
            module.setup("fit")
        builder.assert_called_once_with(
            case.eager, batch_size=2, workers=2, seed=17, world_size=2, rank=1,
            pin_memory=True, persistent_workers=False, prefetch_factor=3,
            multiprocessing_context="spawn",
        )

    @unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
    def test_execution_controls_reach_lazy_batch_builder(self):
        """This test aims to verify that TrajectoryData forwards lazy loader controls.

        Test ID: TS06
        Given: A Well SourceCase and explicit loader execution controls.
        When: Set up the data module with a captured lazy batch-builder call.
        Expect: Its exact role objects, layout and controls reach make_trajectory_loaders.
        Why: Lazy loading must preserve both declared membership and execution choices.
        """
        case = source_case(self.root, well=True)
        module = TrajectoryData(
            case, batch_size=2, workers=2, seed=17, pin_memory=True,
            persistent_workers=False, prefetch_factor=2, multiprocessing_context="spawn",
        )
        module.trainer = SimpleNamespace(world_size=2, global_rank=1)
        with patch("operatorbench.training.make_trajectory_loaders") as builder:
            module.setup("fit")
        builder.assert_called_once_with(
            train=case.train, val=case.val, test=case.test, layout=case.layout,
            batch_size=2, workers=2, seed=17, world_size=2, rank=1,
            pin_memory=True, persistent_workers=False, prefetch_factor=2,
            multiprocessing_context="spawn",
        )


if __name__ == "__main__":
    unittest.main()
