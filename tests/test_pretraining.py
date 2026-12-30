"""Check train-only transport windows and Lightning pretraining."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

import lightning.pytorch as pl
import numpy as np
import torch

from operatorbench.data.containers import CaseData, RoleData
from operatorbench.data.data_config import parse_case_config
from operatorbench.data.case_data import load_source_case
from operatorbench.training.losses import rollout_loss
from operatorbench.training.rollout import rollout
from operatorbench.models import FNO2d, LSNO
from operatorbench.training.transport_pretraining import (
    PretrainingData,
    TransportPretraining,
    make_pretrainer,
)
from operatorbench.training.rollout_training import (
    RolloutTraining,
    TrajectoryData,
    make_trainer,
)
from operatorbench.data.trajectories import TrajectoryDataset

from test_training_sources import source_case

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "lsno-bench-github" / "lsno-bench")
)
from lsno_bench import train as reference


def make_case(train_count=4, val_count=2, test_count=2, frames=4, history=2):
    """Create trajectories whose values encode role, record and frame."""
    pattern = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8, 1) / 100

    def role(start, count):
        records = torch.arange(start, start + count, dtype=torch.float32).reshape(
            -1, 1, 1, 1, 1
        )
        times = torch.arange(frames, dtype=torch.float32).reshape(1, -1, 1, 1, 1)
        values = 1 + records * 0.1 + times * 0.2 + pattern
        ids = tuple(str(i) for i in range(start, start + count))
        return RoleData(values, ids, ids, ("source",) * count)

    return CaseData(
        "case",
        Path("."),
        0,
        role(0, train_count),
        role(train_count, val_count),
        role(train_count + val_count, test_count),
        np.arange(frames),
        history,
    )


def model(*, static_channels=0):
    """Make a small LSNO with nonzero transport weights."""
    result = LSNO(
        2,
        1,
        8,
        static_channels=static_channels,
        shears=(),
        core_width=2,
        core_layers=1,
        warp_flows=1,
        warp_width=2,
        warp_modes=2,
        warp_layers=1,
        warp_sigma=0.5,
        warp_steps=1,
    )
    with torch.no_grad():
        result.warp.proj[-1].weight.normal_(0, 0.01)
    return result


def data_module(case, *, batch_size=4, workers=0, seed=17, world_size=1, rank=0):
    data = PretrainingData(case, batch_size=batch_size, workers=workers, seed=seed)
    data.trainer = SimpleNamespace(world_size=world_size, global_rank=rank)
    data.setup("fit")
    return data


class CheckWarpSynchronization(pl.Callback):
    """Compare each warp parameter across distributed workers."""

    def on_train_end(self, trainer, module):
        for name, parameter in module.model.warp.named_parameters():
            value = parameter.detach()
            if value.is_complex():
                value = torch.view_as_real(value)
            gathered = module.all_gather(value.contiguous())
            torch.testing.assert_close(gathered[0], gathered[1], msg=name)


class WindowTests(unittest.TestCase):
    def test_pretraining_rejects_invalid_batch_size(self):
        """This test aims to verify that pretraining requires positive integer batch sizes.

        Test ID: PT37
        Given: Batch sizes zero, negative one, True and 1.5.
        When: Set up training windows using each declared batch size.
        Expect: Each value raises TypeError or ValueError naming batch_size.
        Why: Direct window setup must retain batching validation without building rollout loaders.
        """
        for size in (0, -1, True, 1.5):
            with (
                self.subTest(batch_size=size),
                self.assertRaisesRegex((TypeError, ValueError), "batch_size"),
            ):
                data_module(make_case(), batch_size=size)

    def test_pretraining_rejects_invalid_worker_count(self):
        """This test aims to verify that pretraining requires nonnegative integer worker counts.

        Test ID: PT38
        Given: Worker counts negative one, True and 1.5.
        When: Set up training windows using each declared worker count.
        Expect: Each value raises TypeError or ValueError naming workers.
        Why: Window loading must reject malformed execution settings before creating workers.
        """
        for workers in (-1, True, 1.5):
            with (
                self.subTest(workers=workers),
                self.assertRaisesRegex((TypeError, ValueError), "workers"),
            ):
                data_module(make_case(), workers=workers)

    def test_pretraining_rejects_invalid_sampler_seed(self):
        """This test aims to verify that pretraining requires a nonnegative integer seed.

        Test ID: PT39
        Given: Sampler seeds negative one, True and 1.5.
        When: Set up training windows using each declared seed.
        Expect: Each value raises TypeError or ValueError naming seed.
        Why: The window permutation must retain its explicit reproducible seed contract.
        """
        for seed in (-1, True, 1.5):
            with (
                self.subTest(seed=seed),
                self.assertRaisesRegex((TypeError, ValueError), "seed"),
            ):
                data_module(make_case(), seed=seed)

    def test_pretraining_windows_use_saved_datum_training_role(self):
        """This test aims to verify that pretraining consumes a saved Datum training role.

        Test ID: PT36
        Given: Six generated trajectories in three saved disjoint roles with 50 frames.
        When: Prepare and inspect the training windows.
        Expect: The dataset has 80 windows and its first pair matches the saved training trajectory.
        Why: Real generated data must enter pretraining without replacing its split or frame order.
        """
        example = (
            Path(__file__).resolve().parents[1] / "examples" / "all_experiments.json"
        )
        config = json.loads(example.read_text(encoding="utf-8"))
        case_config = next(
            case
            for case in config["data"]["cases"]
            if case["name"] == "diffusion_isotropic"
        )
        case_config["split"]["n_splits"] = 3
        case_config["folds"] = [0]
        source = case_config["source"]
        source["n_records"] = 6
        parameters = source["parameters"]
        del parameters["diffusivities"]
        parameters.update(N=8, ic_max_mode=3, diffusion_trace=0.02)
        with tempfile.TemporaryDirectory() as directory:
            case_config["artifact_path"] = "data"
            spec = parse_case_config(case_config, base_dir=directory)
            case = load_source_case(spec, 0).eager
            dataset = data_module(case).loader.dataset
            context, target = dataset[0]
        self.assertEqual(len(dataset), 80)
        torch.testing.assert_close(context, case.train.trajectories[0, :10])
        torch.testing.assert_close(target, case.train.trajectories[0, 10:11])

    def test_different_epochs_reshuffle_training_windows(self):
        """This test aims to verify that pretraining changes its permutation between epochs.

        Test ID: PT27
        Given: Eight training windows and seed 17.
        When: Inspect the sampler at epochs zero and one.
        Expect: The orders differ.
        Why: Teacher-forced training reshuffles its windows each epoch.
        """
        sampler = data_module(make_case()).loader.sampler
        sampler.set_epoch(0)
        first = list(sampler)
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))

    def test_pretraining_keeps_partial_batch(self):
        """This test aims to verify that pretraining retains its last partial batch.

        Test ID: PT28
        Given: Eight training windows and batch size three.
        When: Iterate the pretraining loader.
        Expect: Batch sizes are three, three and two.
        Why: Every teacher-forced pair must be available in each epoch.
        """
        sizes = [
            len(context) for context, _ in data_module(make_case(), batch_size=3).loader
        ]
        self.assertEqual(sizes, [3, 3, 2])

    def test_all_windows_match_training_frames(self):
        """This test aims to verify that pretraining indexes every valid training window.

        Test ID: PT01
        Given: Four training trajectories with four frames and a two-frame history.
        When: Inspect each indexed window in trajectory and time order.
        Expect: Each context and next frame match the corresponding training trajectory slice.
        Why: Teacher-forced pairs must include every valid starting time without crossing trajectories.
        """
        case = make_case()
        dataset = data_module(case).loader.dataset
        self.assertEqual(len(dataset), 8)
        for index in range(8):
            trajectory, start = divmod(index, 2)
            context, target = dataset[index]
            torch.testing.assert_close(
                context, case.train.trajectories[trajectory, start : start + 2]
            )
            torch.testing.assert_close(
                target, case.train.trajectories[trajectory, start + 2 : start + 3]
            )

    def test_validation_and_test_values_are_not_used(self):
        """This test aims to verify that pretraining windows draw values only from training trajectories.

        Test ID: PT02
        Given: Train, validation and test trajectories with different encoded record values.
        When: Inspect the dataset's source trajectories.
        Expect: They match the training role and contain no validation or test record values.
        Why: Pretraining on held-out trajectories would leak evaluation data.
        """
        case = make_case()
        dataset = data_module(case).loader.dataset
        source = dataset.trajectories.trajectories
        self.assertIs(source, case.train.trajectories)
        self.assertLess(
            source[:, 0, 0, 0, 0].max().item(),
            case.val.trajectories[:, 0, 0, 0, 0].min().item(),
        )

    def test_fifty_frames_create_forty_windows_per_trajectory(self):
        """This test aims to verify that pretraining creates the expected number of windows.

        Test ID: PT03
        Given: Four training trajectories with 50 frames and a ten-frame history.
        When: Build the window dataset.
        Expect: It contains 160 samples.
        Why: Each trajectory has one one-step target for each of its final 40 frames.
        """
        data = data_module(make_case(frames=50, history=10))
        self.assertEqual(len(data.loader.dataset), 160)

    def test_epoch_shuffle_is_reproducible(self):
        """This test aims to verify that pretraining reproduces a seeded window permutation.

        Test ID: PT04
        Given: Two window samplers with seed 17 at epoch three.
        When: Compare their index orders.
        Expect: The permutations match.
        Why: A fixed seed and epoch must reproduce the pretraining order.
        """
        first, second = data_module(make_case()), data_module(make_case())
        first.loader.sampler.set_epoch(3)
        second.loader.sampler.set_epoch(3)
        self.assertEqual(list(first.loader.sampler), list(second.loader.sampler))

    def test_distributed_windows_are_disjoint_and_complete(self):
        """This test aims to verify that eight ranks partition every pretraining window once.

        Test ID: PT05
        Given: Four training trajectories producing eight windows and eight ranks.
        When: Combine the eight sampler index lists at one epoch.
        Expect: Each window index from zero through seven appears exactly once.
        Why: Distributed pretraining must not repeat or drop a teacher-forced pair.
        """
        case = make_case(val_count=3, test_count=3)
        indices = []
        for rank in range(8):
            data = data_module(case, world_size=8, rank=rank)
            indices.extend(data.loader.sampler)
        self.assertCountEqual(indices, range(8))

    def test_nondivisible_windows_are_padded(self):
        """This test aims to verify that distributed pretraining pads an uneven window count.

        Test ID: PT06
        Given: Six train windows and four ranks.
        When: Interleave all four rank assignments in their shared global order.
        Expect: Every original index appears before two repeated prefix assignments.
        Why: Equal rank lengths must synchronize optimization without dropping training windows.
        """
        case = make_case(train_count=3)
        shards = [
            list(data_module(case, world_size=4, rank=rank).loader.sampler)
            for rank in range(4)
        ]
        self.assertEqual([len(shard) for shard in shards], [2, 2, 2, 2])
        ordered = [index for group in zip(*shards) for index in group]
        self.assertCountEqual(ordered[:6], range(6))
        self.assertEqual(ordered[6:], ordered[:2])

    def test_generated_source_case_uses_all_one_step_starts(self):
        """This test aims to verify that pretraining unwraps an eager generated SourceCase.

        Test ID: PT42
        Given: Two saved generated training trajectories, three frames and history one.
        When: Build pretraining data directly from the SourceCase.
        Expect: Four windows with each saved frame followed by exactly its next frame.
        Why: Generated and external sources must share the same teacher-forced objective.
        """
        with tempfile.TemporaryDirectory() as directory:
            case = source_case(Path(directory))
            dataset = data_module(case).loader.dataset
            self.assertEqual(len(dataset), 4)
            for index in range(4):
                trajectory, start = divmod(index, 2)
                context, target = dataset[index]
                torch.testing.assert_close(
                    context,
                    case.eager.train.trajectories[trajectory, start : start + 1],
                )
                torch.testing.assert_close(
                    target,
                    case.eager.train.trajectories[trajectory, start + 1 : start + 2],
                )

    def test_lazy_setup_never_reads_trajectory_values(self):
        """This test aims to verify that pretraining setup uses lazy membership metadata only.

        Test ID: PT43
        Given: A real local Well SourceCase and trajectory reads that deliberately fail.
        When: Set up one-step pretraining windows.
        Expect: Setup succeeds with four windows and no trajectory access.
        Why: Setup must neither materialize the collection nor inspect held-out values.
        """
        with tempfile.TemporaryDirectory() as directory:
            case = source_case(Path(directory), well=True)
            with patch.object(
                TrajectoryDataset, "__getitem__", side_effect=AssertionError("read")
            ):
                data = data_module(case)
            self.assertEqual(len(data.loader.dataset), 4)

    def test_lazy_iteration_reads_only_training_role(self):
        """This test aims to verify that lazy pretraining never fetches held-out trajectories.

        Test ID: PT44
        Given: Official Well roles with held-out access configured to fail immediately.
        When: Consume every pretraining batch.
        Expect: Only training datasets are accessed and all four one-step windows are returned.
        Why: External-source pretraining must preserve official membership without leakage.
        """
        with tempfile.TemporaryDirectory() as directory:
            case = source_case(Path(directory), well=True)
            original = TrajectoryDataset.__getitem__
            reads = []

            def train_only(dataset, index):
                self.assertIs(dataset, case.train)
                reads.append(index)
                return original(dataset, index)

            with patch.object(TrajectoryDataset, "__getitem__", train_only):
                data = data_module(case)
                samples = sum(len(context) for context, _ in data.loader)
            self.assertEqual(samples, 4)
            self.assertCountEqual(reads, [0, 1])

    def test_static_fields_follow_each_training_window(self):
        """This test aims to verify that eager pretraining retains per-trajectory conditioning.

        Test ID: PT45
        Given: Separate role geometry tensors and two starting windows per training trajectory.
        When: Fetch every pretraining window directly.
        Expect: Each sample includes the unchanged geometry of its training trajectory.
        Why: Stationary inputs must stay paired with their source across shifted histories.
        """
        case = make_case()
        roles = {}
        for name in ("train", "val", "test"):
            role = getattr(case, name)
            static = torch.arange(len(role.trajectories), dtype=torch.float32)
            static = static.reshape(-1, 1, 1, 1).expand(-1, 8, 8, 1).clone()
            roles[name] = replace(role, static_fields=static)
        case = replace(case, **roles)
        dataset = data_module(case).loader.dataset
        for index in range(8):
            _, target, static = dataset[index]
            torch.testing.assert_close(static, case.train.static_fields[index // 2])
            self.assertEqual(target.shape[0], 1)

    def test_loader_controls_reach_common_builder(self):
        """This test aims to verify that pretraining forwards every loader execution control.

        Test ID: PT46
        Given: Explicit worker, pinning, persistence, prefetch, context and rank settings.
        When: Set up pretraining with the common eager builder captured.
        Expect: All controls arrive unchanged, with one-step targets and stride one.
        Why: Lazy and eager pretraining need the same configurable transfer and worker behavior.
        """
        case = make_case()
        data = PretrainingData(
            case,
            batch_size=3,
            workers=2,
            seed=19,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=3,
            multiprocessing_context="spawn",
        )
        data.trainer = SimpleNamespace(world_size=4, global_rank=2)
        with patch("operatorbench.training.rollout_training.make_loaders") as builder:
            data.setup("fit")
        builder.assert_called_once_with(
            case,
            batch_size=3,
            workers=2,
            seed=19,
            world_size=4,
            rank=2,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=3,
            multiprocessing_context="spawn",
            rollout_steps=1,
            window_stride=1,
        )

    def test_overlapping_groups_are_rejected(self):
        """This test aims to verify that pretraining rejects a train group shared with validation.

        Test ID: PT07
        Given: A validation record declared in a training scientific group.
        When: Set up pretraining data.
        Expect: A ValueError identifies the overlapping groups.
        Why: A held-out fragment of a training trajectory is data leakage.
        """
        case = make_case()
        val = replace(
            case.val, group_ids=(case.train.group_ids[0], case.val.group_ids[1])
        )
        with self.assertRaisesRegex(
            ValueError, "group IDs overlap between train and val"
        ):
            data_module(replace(case, val=val))


class PretrainingTests(unittest.TestCase):
    def test_static_pretraining_normalizes_only_dynamic_fields(self):
        """This test aims to verify that normalized pretraining preserves static model inputs.

        Test ID: PT47
        Given: Zero transport, histories two, next targets four, scale two and a binary mask.
        When: Compute the one-step MSE and capture the actual LSNO input.
        Expect: Dynamic inputs are one, the mask is unchanged and normalized loss is one.
        Why: Geometry must condition transport without entering the forecast scale or target loss.
        """
        original = model(static_channels=1)
        torch.nn.init.zeros_(original.warp.proj[-1].weight)
        torch.nn.init.zeros_(original.warp.proj[-1].bias)
        module = TransportPretraining(
            original, loss="mse", normalization_scale=torch.tensor([2.0])
        )
        context = torch.full((2, 2, 8, 8, 1), 2.0)
        target = torch.full((2, 1, 8, 8, 1), 4.0)
        static = torch.zeros((2, 8, 8, 1))
        static[:, :, 3:] = 1
        captured = []
        handle = original.register_forward_pre_hook(
            lambda _, inputs: captured.append(inputs[0].detach().clone())
        )
        try:
            with patch.object(module, "log_dict"):
                loss = module.training_step((context, target, static), 0)
            torch.testing.assert_close(captured[0][:, :2], torch.ones((2, 2, 8, 8)))
            torch.testing.assert_close(captured[0][:, 2:], static.permute(0, 3, 1, 2))
            torch.testing.assert_close(loss, torch.tensor(1.0), rtol=1e-5, atol=1e-5)
        finally:
            handle.remove()
            module.joint_model()

    def test_pretraining_rejects_malformed_batch_structure(self):
        """This test aims to verify that pretraining rejects ambiguous batch fields.

        Test ID: PT48
        Given: A batch missing its target, with an extra fourth tensor, or mapping form.
        When: Compute a transport pretraining step.
        Expect: ValueError names context, targets and optional static fields.
        Why: Unexpected batch structure must not silently discard scientific inputs.
        """
        module = TransportPretraining(model(), loss="mse")
        value = torch.ones((1, 2, 8, 8, 1))
        try:
            for batch in ((value,), (value, value, value, value), {"data": value}):
                with self.subTest(batch_type=type(batch).__name__):
                    with self.assertRaisesRegex(ValueError, "context, targets"):
                        module.training_step(batch, 0)
        finally:
            module.joint_model()

    def test_nonfinite_backward_stops_before_optimizer_update(self):
        """This test aims to verify that transport pretraining rejects nonfinite gradients before updating weights.

        Test ID: PT41
        Given: A real LSNO with finite predictions and a warp gradient hook returning NaN or infinity.
        When: Fit one transport-pretraining batch with Adam.
        Expect: A gradient error identifies the warp projection and every model parameter remains unchanged.
        Why: A finite forward loss must not allow a bad backward pass to corrupt the checkpoint or joint model.
        """
        for invalid in (float("nan"), float("inf")):
            with self.subTest(gradient=invalid):
                original = model()
                before = {
                    name: value.detach().clone()
                    for name, value in original.named_parameters()
                }
                handle = original.warp.proj[-1].weight.register_hook(
                    lambda gradient: torch.full_like(gradient, invalid)
                )
                module = TransportPretraining(original, loss="mse")
                run = pl.Trainer(
                    accelerator="cpu",
                    devices=1,
                    max_epochs=1,
                    limit_train_batches=1,
                    logger=False,
                    enable_checkpointing=False,
                    enable_progress_bar=False,
                    enable_model_summary=False,
                )
                try:
                    with self.assertRaisesRegex(
                        ValueError, r"gradient norm is nonfinite.*proj\.2\.weight"
                    ):
                        run.fit(
                            module,
                            datamodule=PretrainingData(
                                make_case(), batch_size=4, workers=0, seed=17
                            ),
                        )
                    for name, value in original.named_parameters():
                        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
                finally:
                    handle.remove()
                    module.joint_model()

    def test_pretraining_logs_each_objective_component(self):
        """This test aims to verify that pretraining logs its objective components consistently.

        Test ID: PT40
        Given: Two constant histories at two, next frames at four and zero initial transport.
        When: Compute one MSE pretraining step and capture its epoch metrics.
        Expect: Loss and task are four, velocity is zero, and all metrics use synchronized batch-weighted epochs.
        Why: Consolidated logging must preserve the scientific values and distributed reduction settings.
        """
        operator = model()
        torch.nn.init.zeros_(operator.warp.proj[-1].weight)
        module = TransportPretraining(operator, loss="mse")
        context = torch.full((2, 2, 8, 8, 1), 2.0)
        target = torch.full((2, 1, 8, 8, 1), 4.0)
        with patch.object(module, "log_dict") as log:
            module.training_step((context, target), 0)
        log.assert_called_once()
        metrics = log.call_args.args[0]
        self.assertEqual(
            set(metrics), {"pretrain/loss", "pretrain/task", "pretrain/velocity"}
        )
        torch.testing.assert_close(metrics["pretrain/loss"], torch.tensor(4.0))
        torch.testing.assert_close(metrics["pretrain/task"], torch.tensor(4.0))
        torch.testing.assert_close(metrics["pretrain/velocity"], torch.tensor(0.0))
        self.assertEqual(
            log.call_args.kwargs,
            {"on_step": False, "on_epoch": True, "batch_size": 2, "sync_dist": True},
        )

    def test_invalid_pretraining_epoch_count_is_rejected(self):
        """This test aims to verify that make_pretrainer requires a positive integer duration.

        Test ID: PT29
        Given: Zero, negative, boolean and fractional pretraining epoch counts.
        When: Create a pretrainer with each count.
        Expect: Each raises an error identifying pretrain_epochs.
        Why: A pretraining run must have an explicit, valid duration.
        """
        with tempfile.TemporaryDirectory() as directory:
            for value in (0, -1, True, 1.5):
                with (
                    self.subTest(value=value),
                    self.assertRaisesRegex((TypeError, ValueError), "pretrain_epochs"),
                ):
                    make_pretrainer(
                        output_dir=directory,
                        accelerator="cpu",
                        devices=1,
                        pretrain_epochs=value,
                    )

    def test_invalid_joint_epoch_count_is_rejected(self):
        """This test aims to verify that make_pretrainer requires valid joint epochs.

        Test ID: PT30
        Given: Zero, negative, boolean and fractional joint epoch counts.
        When: Create a pretrainer with each count.
        Expect: Each raises an error identifying joint_epochs.
        Why: The default transport duration is calculated from the joint duration.
        """
        with tempfile.TemporaryDirectory() as directory:
            for value in (0, -1, True, 1.5):
                with (
                    self.subTest(value=value),
                    self.assertRaisesRegex((TypeError, ValueError), "joint_epochs"),
                ):
                    make_pretrainer(
                        output_dir=directory,
                        accelerator="cpu",
                        devices=1,
                        joint_epochs=value,
                    )

    def test_small_joint_budget_still_has_one_pretraining_epoch(self):
        """This test aims to verify that the default pretraining budget is at least one epoch.

        Test ID: PT31
        Given: A nine-epoch joint-training budget and no pretraining override.
        When: Create a pretrainer.
        Expect: Its epoch budget is one.
        Why: The default stage duration cannot round down to zero.
        """
        with tempfile.TemporaryDirectory() as directory:
            run = make_pretrainer(
                output_dir=directory, accelerator="cpu", devices=1, joint_epochs=9
            )
            self.assertEqual(run.max_epochs, 1)

    def test_unknown_pretraining_loss_is_rejected(self):
        """This test aims to verify that pretraining rejects an unknown loss name.

        Test ID: PT32
        Given: An LSNO and an unrecognized loss name.
        When: Construct a pretraining module.
        Expect: A ValueError lists the supported losses.
        Why: A configuration typo must not silently select another objective.
        """
        with self.assertRaisesRegex(ValueError, "relative_l2 or mse"):
            TransportPretraining(model(), loss="l2")

    def test_invalid_pretraining_learning_rate_is_rejected(self):
        """This test aims to verify that pretraining requires a positive finite learning rate.

        Test ID: PT33
        Given: Zero, negative, infinite, boolean and string learning rates.
        When: Construct a pretraining module with each rate.
        Expect: Each raises an error identifying learning_rate.
        Why: Adam must receive an explicit usable learning rate.
        """
        for value in (0, -1, float("inf"), True, "0.1"):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex((TypeError, ValueError), "learning_rate"),
            ):
                TransportPretraining(model(), loss="mse", learning_rate=value)

    def test_pretrainer_rejects_already_warp_only_model(self):
        """This test aims to verify that pretraining rejects an LSNO already in warp-only mode.

        Test ID: PT34
        Given: An LSNO with warp_only already true.
        When: Construct a pretraining module.
        Expect: A ValueError requires warp_only=False initially.
        Why: The pretrainer must own the transition into and out of transport-only mode.
        """
        original = model()
        original.warp_only = True
        with self.assertRaisesRegex(ValueError, "warp_only=False"):
            TransportPretraining(original, loss="mse")

    def test_pretrainer_requires_trainable_warp(self):
        """This test aims to verify that pretraining rejects a fully frozen warp.

        Test ID: PT35
        Given: An LSNO whose warp parameters are all frozen.
        When: Construct a pretraining module.
        Expect: A ValueError requires trainable warp parameters.
        Why: A fully frozen transport model cannot learn during pretraining.
        """
        original = model()
        original.warp.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "trainable parameters"):
            TransportPretraining(original, loss="mse")

    def test_pretraining_rejects_model_after_joint_handoff(self):
        """This test aims to verify that a completed pretrainer cannot run in joint mode.

        Test ID: PT24
        Given: A pretraining module whose model was restored for joint training.
        When: Attempt another transport pretraining step.
        Expect: A ValueError requires warp_only=True.
        Why: The transport optimizer must not silently run the shearlet core.
        """
        module = TransportPretraining(model(), loss="mse")
        module.joint_model()
        batch = next(iter(data_module(make_case()).loader))
        with self.assertRaisesRegex(ValueError, "warp_only=True"):
            module.training_step(batch, 0)

    def test_distributed_pretraining_can_continue_to_joint_training(self):
        """This test aims to verify that a distributed pretrained model can train jointly.

        Test ID: PT25
        Given: An LSNO pretrained with two CPU workers.
        When: Restore it and run a two-worker joint-training epoch.
        Expect: At least one shearlet-core parameter changes.
        Why: The handoff must restore trainability after distributed pretraining.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        torch.manual_seed(52)
        case = make_case()
        module = TransportPretraining(model(), loss="mse")
        with tempfile.TemporaryDirectory() as directory:
            pretrainer = make_pretrainer(
                output_dir=Path(directory) / "pre",
                accelerator="cpu",
                devices=2,
                strategy="ddp_fork",
                pretrain_epochs=1,
            )
            pretrainer.fit(
                module,
                datamodule=PretrainingData(case, batch_size=2, workers=0, seed=17),
            )
            joint = module.joint_model()
            before = [p.detach().clone() for p in joint.core.parameters()]
            trainer = make_trainer(
                output_dir=Path(directory) / "joint",
                accelerator="cpu",
                devices=2,
                strategy="ddp_fork",
                max_epochs=1,
            )
            trainer.fit(
                RolloutTraining(joint, loss="mse", checkpoint_steps=False),
                datamodule=TrajectoryData(case, batch_size=1, workers=0, seed=17),
            )
        self.assertTrue(
            any(
                not torch.equal(p, old)
                for p, old in zip(joint.core.parameters(), before)
            )
        )

    def test_pretraining_checkpoint_resume_matches_uninterrupted_run(self):
        """This test aims to verify that a pretraining checkpoint resumes the same run.

        Test ID: PT22
        Given: Identical LSNO models and two epochs of seeded training windows.
        When: Train one model continuously and resume the other after epoch one.
        Expect: Their warp parameters agree.
        Why: Resuming must restore the transport optimizer and epoch shuffle.
        """
        torch.manual_seed(50)
        initial = model()
        full = TransportPretraining(deepcopy(initial), loss="mse")
        partial = TransportPretraining(deepcopy(initial), loss="mse")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            full_trainer = make_pretrainer(
                output_dir=path / "full",
                accelerator="cpu",
                devices=1,
                pretrain_epochs=2,
            )
            full_trainer.fit(
                full,
                datamodule=PretrainingData(
                    make_case(), batch_size=4, workers=0, seed=17
                ),
            )
            partial_trainer = make_pretrainer(
                output_dir=path / "resume",
                accelerator="cpu",
                devices=1,
                pretrain_epochs=1,
            )
            partial_trainer.fit(
                partial,
                datamodule=PretrainingData(
                    make_case(), batch_size=4, workers=0, seed=17
                ),
            )
            resumed = TransportPretraining(deepcopy(initial), loss="mse")
            resumed_trainer = make_pretrainer(
                output_dir=path / "resume",
                accelerator="cpu",
                devices=1,
                pretrain_epochs=2,
            )
            resumed_trainer.fit(
                resumed,
                datamodule=PretrainingData(
                    make_case(), batch_size=4, workers=0, seed=17
                ),
                ckpt_path=path / "resume" / "checkpoints" / "last.ckpt",
            )
        for (name, first), (_, second) in zip(
            full.model.warp.named_parameters(), resumed.model.warp.named_parameters()
        ):
            with self.subTest(parameter=name):
                torch.testing.assert_close(first, second)
        full.joint_model()
        partial.joint_model()
        resumed.joint_model()

    def test_joint_training_updates_core_after_pretraining(self):
        """This test aims to verify that the pretrained model can proceed to joint training.

        Test ID: PT23
        Given: An LSNO after one transport-only training epoch.
        When: Restore the joint model and train one rollout epoch.
        Expect: At least one core parameter changes during joint training.
        Why: The stage handoff must re-enable the shearlet core and a fresh optimizer.
        """
        torch.manual_seed(51)
        module = TransportPretraining(model(), loss="mse")
        case = make_case()
        with tempfile.TemporaryDirectory() as directory:
            pretrainer = make_pretrainer(
                output_dir=Path(directory) / "pre",
                accelerator="cpu",
                devices=1,
                pretrain_epochs=1,
            )
            pretrainer.fit(
                module,
                datamodule=PretrainingData(case, batch_size=4, workers=0, seed=17),
            )
            joint = module.joint_model()
            before = [p.detach().clone() for p in joint.core.parameters()]
            trainer = make_trainer(
                output_dir=Path(directory) / "joint",
                accelerator="cpu",
                devices=1,
                max_epochs=1,
            )
            trainer.fit(
                RolloutTraining(joint, loss="mse", checkpoint_steps=False),
                datamodule=TrajectoryData(case, batch_size=2, workers=0, seed=17),
            )
        self.assertTrue(
            any(
                not torch.equal(p, old)
                for p, old in zip(joint.core.parameters(), before)
            )
        )

    def test_two_rank_pretraining_synchronizes_warp(self):
        """This test aims to verify that two Lightning workers synchronize warp parameters.

        Test ID: PT21
        Given: A small LSNO and two disjoint CPU window shards.
        When: Run a distributed transport-only epoch.
        Expect: Every warp parameter agrees across the two ranks.
        Why: All workers must finish pretraining with the same transport model.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        module = TransportPretraining(model(), loss="mse")
        with tempfile.TemporaryDirectory() as directory:
            run = make_pretrainer(
                output_dir=directory,
                accelerator="cpu",
                devices=2,
                strategy="ddp_fork",
                pretrain_epochs=1,
            )
            run.callbacks.append(CheckWarpSynchronization())
            run.fit(
                module,
                datamodule=PretrainingData(
                    make_case(), batch_size=2, workers=0, seed=17
                ),
            )
        module.joint_model()

    def test_stream_bias_shift_leaves_velocity_unchanged_within_precision(self):
        """This test aims to verify that a small constant stream bias does not change velocity.

        Test ID: PT20
        Given: An LSNO warp and its predicted velocity on a spatial field.
        When: Add 0.001 to the final stream-function bias.
        Expect: The velocities agree within float32 tolerance.
        Why: A constant stream offset vanishes under differentiation, apart from roundoff.
        """
        torch.manual_seed(48)
        original = model()
        context = make_case().train.trajectories[:, :2]
        inputs = context.permute(0, 1, 4, 2, 3).reshape(4, 2, 8, 8)
        first = original.warp.velocities(inputs)[0]
        with torch.no_grad():
            original.warp.proj[-1].bias.add_(0.001)
        second = original.warp.velocities(inputs)[0]
        torch.testing.assert_close(first, second, rtol=1e-4, atol=2e-6)

    def test_only_warp_parameters_are_optimized(self):
        """This test aims to verify that transport pretraining configures Adam for the warp only.

        Test ID: PT08
        Given: An LSNO and a transport-pretraining module.
        When: Inspect the optimizer's parameter groups.
        Expect: Their parameters are exactly the model's warp parameters.
        Why: The shearlet core must not be updated during transport pretraining.
        """
        original = model()
        module = TransportPretraining(original, loss="mse")
        optimizer = module.configure_optimizers()
        actual = {id(p) for group in optimizer.param_groups for p in group["params"]}
        expected = {id(p) for p in original.warp.parameters()}
        self.assertEqual(actual, expected)
        module.joint_model()

    def test_pretraining_uses_adam_without_weight_decay(self):
        """This test aims to verify that transport pretraining uses the reference optimizer settings.

        Test ID: PT09
        Given: An LSNO pretrainer with learning rate 0.002.
        When: Inspect its optimizer.
        Expect: It is Adam with learning rate 0.002 and zero weight decay.
        Why: Pretraining uses a separate optimizer without a weight decay penalty.
        """
        module = TransportPretraining(model(), loss="mse", learning_rate=0.002)
        optimizer = module.configure_optimizers()
        self.assertIsInstance(optimizer, torch.optim.Adam)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.002)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0)
        module.joint_model()

    def test_pretraining_objective_matches_reference(self):
        """This test aims to verify that pretraining computes task loss plus velocity penalty.

        Test ID: PT10
        Given: An LSNO, two teacher-forced windows and their next-frame targets.
        When: Compare the pretrainer's objective with the reference step formula.
        Expect: The scalar losses agree.
        Why: Pretraining must not include a second alignment loss or a different reduction.
        """
        case = make_case()
        module = TransportPretraining(model(), loss="relative_l2")
        contexts, targets = next(iter(data_module(case, batch_size=2).loader))
        result = rollout(module.model, contexts, 1)
        actual = rollout_loss(result, targets, "relative_l2").total
        inputs = contexts.permute(0, 1, 4, 2, 3).reshape(2, 2, 8, 8)
        prediction, auxiliary = module.model(inputs)
        target = targets[:, 0].permute(0, 3, 1, 2)
        expected = reference.step_loss(prediction, target, "fno") + auxiliary["reg"]
        torch.testing.assert_close(actual, expected)
        module.joint_model()

    def test_default_pretraining_is_fifty_epochs(self):
        """This test aims to verify that the default pretraining duration is 50 epochs.

        Test ID: PT11
        Given: A pretrainer for the default 500 joint epochs.
        When: Inspect its epoch budget.
        Expect: It runs 50 epochs.
        Why: The default transport stage uses one tenth of joint epochs.
        """
        with tempfile.TemporaryDirectory() as directory:
            run = make_pretrainer(output_dir=directory, accelerator="cpu", devices=1)
            self.assertEqual(run.max_epochs, 50)

    def test_pretrainer_disables_gradient_clipping(self):
        """This test aims to verify that the pretrainer disables gradient clipping.

        Test ID: PT26
        Given: A pretrainer with default settings.
        When: Inspect its clipping threshold.
        Expect: The threshold is zero.
        Why: The transport-only optimizer does not clip gradients in the full recipe.
        """
        with tempfile.TemporaryDirectory() as directory:
            run = make_pretrainer(output_dir=directory, accelerator="cpu", devices=1)
            self.assertEqual(run.gradient_clip_val, 0.0)

    def test_explicit_pretraining_epoch_count_is_used(self):
        """This test aims to verify that make_pretrainer accepts an explicit epoch count.

        Test ID: PT12
        Given: A requested pretraining duration of three epochs.
        When: Create the pretrainer.
        Expect: Its epoch budget is three.
        Why: The number of transport-only epochs must be configurable.
        """
        with tempfile.TemporaryDirectory() as directory:
            run = make_pretrainer(
                output_dir=directory, accelerator="cpu", devices=1, pretrain_epochs=3
            )
            self.assertEqual(run.max_epochs, 3)

    def test_joint_model_restores_original_core_trainability(self):
        """This test aims to verify that joint_model restores each core parameter's trainability.

        Test ID: PT13
        Given: An LSNO with one core parameter already frozen before pretraining.
        When: Enter pretraining and then request the joint model.
        Expect: The original per-parameter requires_grad flags are restored.
        Why: Pretraining must not undo the caller's intentional freezing choices.
        """
        original = model()
        next(original.core.parameters()).requires_grad_(False)
        flags = [p.requires_grad for p in original.core.parameters()]
        module = TransportPretraining(original, loss="mse")
        self.assertTrue(all(not p.requires_grad for p in original.core.parameters()))
        result = module.joint_model()
        self.assertEqual([p.requires_grad for p in result.core.parameters()], flags)

    def test_joint_model_disables_warp_only(self):
        """This test aims to verify that joint_model leaves transport-only mode.

        Test ID: PT14
        Given: An LSNO pretraining module in warp-only mode.
        When: Request the model for joint training.
        Expect: The same model has warp_only=False and can be passed to RolloutTraining.
        Why: Joint training must evaluate the shearlet correction again.
        """
        original = model()
        module = TransportPretraining(original, loss="mse")
        result = module.joint_model()
        self.assertIs(result, original)
        self.assertFalse(result.warp_only)
        self.assertIs(RolloutTraining(result, loss="mse").model, original)

    def test_non_lagrangian_model_is_rejected(self):
        """This test aims to verify that transport pretraining rejects models without a warp.

        Test ID: PT15
        Given: A standard FNO baseline.
        When: Construct a transport-pretraining module.
        Expect: A TypeError requires an LSNO.
        Why: A model without transport cannot perform this stage.
        """
        fno = FNO2d(
            in_channels=2, out_channels=1, hidden_channels=4, n_modes=(4, 4), n_layers=1
        )
        with self.assertRaisesRegex(TypeError, "must be an LSNO"):
            TransportPretraining(fno, loss="mse")

    def test_one_epoch_matches_reference_optimizer_update(self):
        """This test aims to verify that one pretraining update matches the reference.

        Test ID: PT16
        Given: Identical LSNO models and the same explicit shared-loader window order.
        When: Run one teacher-forced pretraining epoch in each implementation.
        Expect: Corresponding warp parameters agree within float32 tolerance.
        Why: The reference defines the transport-stage objective and Adam update;
            identical order also prevents roundoff differences in the constant stream gauge.
        """
        torch.manual_seed(44)
        case = make_case()
        actual = model()
        expected = deepcopy(actual)
        module = TransportPretraining(actual, loss="relative_l2")
        with tempfile.TemporaryDirectory() as directory:
            run = make_pretrainer(
                output_dir=directory, accelerator="cpu", devices=1, pretrain_epochs=1
            )
            run.fit(
                module,
                datamodule=PretrainingData(case, batch_size=8, workers=0, seed=17),
            )
        order = torch.tensor(list(data_module(case).loader.sampler))
        with patch.object(reference.torch, "randperm", return_value=order):
            reference.pretrain_warp(
                expected,
                case.train.trajectories,
                case.history,
                1,
                8,
                0.001,
                "fno",
                lambda text: None,
            )
        for (name, parameter), (_, other) in zip(
            actual.warp.named_parameters(), expected.warp.named_parameters()
        ):
            with self.subTest(parameter=name):
                torch.testing.assert_close(parameter, other, rtol=1e-4, atol=1e-6)
        module.joint_model()

    def test_pretraining_does_not_update_core_parameters(self):
        """This test aims to verify that transport pretraining leaves the shearlet core unchanged.

        Test ID: PT17
        Given: A small LSNO and an epoch of teacher-forced windows.
        When: Run transport-only pretraining.
        Expect: Every core parameter equals its value before training.
        Why: The core belongs to the later joint-training stage.
        """
        torch.manual_seed(45)
        original = model()
        before = {
            name: p.detach().clone() for name, p in original.core.named_parameters()
        }
        module = TransportPretraining(original, loss="mse")
        with tempfile.TemporaryDirectory() as directory:
            run = make_pretrainer(
                output_dir=directory, accelerator="cpu", devices=1, pretrain_epochs=1
            )
            run.fit(
                module,
                datamodule=PretrainingData(
                    make_case(), batch_size=4, workers=0, seed=17
                ),
            )
        for name, parameter in original.core.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        module.joint_model()

    def test_pretraining_updates_warp_parameters(self):
        """This test aims to verify that transport pretraining updates the warp.

        Test ID: PT18
        Given: A small LSNO and teacher-forced training windows.
        When: Run one epoch of transport-only pretraining.
        Expect: At least one warp parameter differs from its initial value.
        Why: The pretraining stage must actually optimize transport.
        """
        torch.manual_seed(46)
        original = model()
        before = [p.detach().clone() for p in original.warp.parameters()]
        module = TransportPretraining(original, loss="mse")
        with tempfile.TemporaryDirectory() as directory:
            run = make_pretrainer(
                output_dir=directory, accelerator="cpu", devices=1, pretrain_epochs=1
            )
            run.fit(
                module,
                datamodule=PretrainingData(
                    make_case(), batch_size=4, workers=0, seed=17
                ),
            )
        self.assertTrue(
            any(
                not torch.equal(p, old)
                for p, old in zip(original.warp.parameters(), before)
            )
        )
        module.joint_model()

    def test_two_rank_pretraining_matches_single_rank_predictions(self):
        """This test aims to verify that two-rank pretraining matches single-rank predictions.

        Test ID: PT19
        Given: Identical LSNO models, training windows and a global batch size of four.
        When: Train for two epochs with one rank and with two CPU ranks.
        Expect: Their transported predictions agree within float32 tolerance.
        Why: Distributed gradient reductions should produce an equivalent learned transport.
        """
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        torch.manual_seed(47)
        first = model()
        second = deepcopy(first)
        single = TransportPretraining(first, loss="mse")
        distributed = TransportPretraining(second, loss="mse")
        with tempfile.TemporaryDirectory() as directory:
            run = make_pretrainer(
                output_dir=Path(directory) / "single",
                accelerator="cpu",
                devices=1,
                pretrain_epochs=2,
            )
            run.fit(
                single,
                datamodule=PretrainingData(
                    make_case(), batch_size=4, workers=0, seed=17
                ),
            )
            run = make_pretrainer(
                output_dir=Path(directory) / "ddp",
                accelerator="cpu",
                devices=2,
                strategy="ddp_fork",
                pretrain_epochs=2,
            )
            run.fit(
                distributed,
                datamodule=PretrainingData(
                    make_case(), batch_size=2, workers=0, seed=17
                ),
            )
        context = make_case().train.trajectories[:, :2]
        first_predictions = rollout(first, context, 1).predictions
        second_predictions = rollout(second, context, 1).predictions
        torch.testing.assert_close(
            first_predictions, second_predictions, rtol=1e-4, atol=1e-5
        )
        single.joint_model()
        distributed.joint_model()
