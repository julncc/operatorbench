"""Check that distributed evaluation padding never changes scientific metrics."""

from pathlib import Path
import json
import math
import socket
import tempfile
import unittest
from unittest.mock import patch

from lightning.pytorch.callbacks import ModelCheckpoint
import numpy as np
import torch
from torch import nn

from operatorbench.data.containers import CaseData, RoleData
from operatorbench.training.rollout_training import RolloutTraining, TrajectoryData
from test_training import RecordEpochs, trainer
from test_windows import eager_case


class LastFrameScale(nn.Module):
    """Scale the final dynamic frame and record all model inputs."""

    def __init__(self, channels=1, history=1):
        super().__init__()
        self.channels = channels
        self.history = history
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.inputs = []

    def forward(self, inputs):
        self.inputs.append(inputs.detach().clone())
        history_channels = self.history * self.channels
        frame = inputs[:, history_channels - self.channels : history_channels]
        return frame * self.weight


class RecordPaddedTraining(RecordEpochs):
    """Include completed optimizer steps in the existing per-rank training report."""

    def on_train_end(self, trainer, module):
        super().on_train_end(trainer, module)
        if trainer.is_global_zero:
            path = Path(self.path)
            recorded = json.loads(path.read_text())
            recorded["global_step"] = trainer.global_step
            path.write_text(json.dumps(recorded))


def masked_batch(*, static=False):
    """Return two real two-channel trajectories and one zero-target placeholder."""
    context = torch.tensor(
        [
            [[2.0, 4.0], [4.0, 12.0]],
            [[10.0, 20.0], [20.0, 40.0]],
            [[4.0, 4.0], [8.0, 8.0]],
        ]
    ).reshape(3, 2, 1, 1, 2)
    targets = torch.tensor(
        [[[4.0, 8.0], [2.0, 12.0]], [[0.0, 0.0], [0.0, 0.0]], [[8.0, 4.0], [4.0, 8.0]]]
    ).reshape(3, 2, 1, 1, 2)
    data = (context, targets)
    if static:
        fields = torch.tensor([7.0, 8.0, 9.0]).reshape(3, 1, 1, 1)
        data = (*data, fields)
    return {"data": data, "valid": torch.tensor([True, False, True])}


def evaluate_masked(batch, role="val", *, finish=True):
    """Capture real population totals and the completed epoch's logged means."""
    model = LastFrameScale(channels=2, history=2)
    module = RolloutTraining(
        model,
        loss="mse",
        checkpoint_steps=False,
        normalization_scale=torch.tensor([2.0, 4.0]),
    )
    with patch.object(module, "log_dict") as logged:
        if role == "val":
            module.on_validation_epoch_start()
            module.validation_step(batch, 0)
        else:
            module.on_test_epoch_start()
            module.test_step(batch, 0)
        totals = module._evaluation_totals.clone()
        if finish:
            if role == "val":
                module.on_validation_epoch_end()
            else:
                module.on_test_epoch_end()
            values = logged.call_args.args[0]
            options = logged.call_args.kwargs
        else:
            logged.assert_not_called()
            values, options = {}, {}
    return model, values, options, totals


def padding_case(count):
    """Create exact scalar forecasts with visibly different errors per record."""

    def role(label, rows):
        values = torch.tensor(rows, dtype=torch.float32).reshape(-1, 3, 1, 1, 1)
        ids = tuple(f"{label}-{index}" for index in range(len(rows)))
        return RoleData(values, ids, ids, ("padding-source",) * len(rows))

    rows = [
        [2.0 * (i + 1), float((i + 1) ** 2), float(2 * i + 1)] for i in range(count)
    ]
    return CaseData(
        "padding-case",
        Path("."),
        0,
        role("train", [[2.0, 1.0, 0.5], [4.0, 2.0, 1.0]]),
        role("val", rows),
        role("test", rows),
        np.arange(3),
        1,
    )


def analytic_metrics(count):
    """Compute scalar errors from explicit arithmetic, independently of metric code."""
    squared_errors = []
    ratios = []
    for index in range(count):
        last = 2.0 * (index + 1)
        expected = [float((index + 1) ** 2), float(2 * index + 1)]
        predictions = [last * 0.5, last * 0.25]
        squared_error = sum((p - t) ** 2 for p, t in zip(predictions, expected))
        squared_errors.append(squared_error / (2 * 2.0**2))
        ratios.append(math.sqrt(squared_error / sum(t * t for t in expected)))
    return {
        "task_per_step": sum(squared_errors) / count,
        "relative_l2_full": sum(ratios) / count,
    }


def require_local_network(test):
    """Use the existing distributed-test policy when local sockets are blocked."""
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
    except PermissionError:
        test.skipTest("local networking is unavailable for distributed workers")


def distributed_metrics(count, *, role, batch_size):
    """Execute the real padded loaders and Lightning's distributed reduction."""
    module = RolloutTraining(
        LastFrameScale(),
        loss="mse",
        checkpoint_steps=False,
        normalization_scale=torch.tensor([2.0]),
    )
    data = TrajectoryData(
        padding_case(count), batch_size=batch_size, workers=0, seed=17
    )
    run = trainer(devices=2, strategy="ddp_fork")
    if role == "val":
        return run.validate(module, datamodule=data, verbose=False)[0]
    return run.test(module, datamodule=data, verbose=False)[0]


class MaskedEvaluationTests(unittest.TestCase):
    def test_masked_mse_uses_only_real_normalized_trajectories(self):
        """This test aims to verify that masked evaluation excludes padding from normalized MSE.

        Test ID: DPAD01
        Given: Two real trajectories, one padded zero target and scales two and four.
        When: Evaluate the mixed batch using MSE.
        Expect: The two-channel, two-step mean is exactly 1.7265625.
        Why: Duplicate or synthetic evaluation examples must not alter the task loss.
        """
        _, values, _, _ = evaluate_masked(masked_batch())
        self.assertAlmostEqual(values["val/task_per_step"].item(), 1.7265625)

    def test_masked_relative_l2_uses_physical_units(self):
        """This test aims to verify that masked evaluation computes physical-unit relative L2.

        Test ID: DPAD02
        Given: Two real trajectories with unequal channel scales and one zero-target pad.
        When: Evaluate the normalized forecast and restore its physical units.
        Expect: The error is the mean of sqrt(90/228) and sqrt(56/160).
        Why: Masking must preserve physical-unit metrics and exclude undefined padded ratios.
        """
        _, values, _, _ = evaluate_masked(masked_batch())
        expected = (math.sqrt(90 / 228) + math.sqrt(56 / 160)) / 2
        self.assertAlmostEqual(values["val/relative_l2_full"].item(), expected)

    def test_masked_batch_forwards_all_entries_before_metric_selection(self):
        """This test aims to verify that masked evaluation forwards padding with real entries.

        Test ID: DPAD03
        Given: A mixed three-entry batch requiring two forecast steps.
        When: Evaluate the batch.
        Expect: Both model calls contain all three entries.
        Why: Every distributed rank must execute the same number of model forwards.
        """
        model, _, _, _ = evaluate_masked(masked_batch())
        self.assertEqual([inputs.shape[0] for inputs in model.inputs], [3, 3])

    def test_masked_batch_accumulates_real_population_weight(self):
        """This test aims to verify that masked evaluation accumulates its real trajectory count.

        Test ID: DPAD04
        Given: A three-entry batch with two real trajectories.
        When: Accumulate validation metrics and finish the epoch.
        Expect: The count is two; already reduced means log once without another rank mean.
        Why: Real observation counts must use a sum reduction, avoiding integer rank averages.
        """
        _, _, options, totals = evaluate_masked(masked_batch())
        self.assertEqual(totals[2].item(), 2)
        self.assertEqual(totals.dtype, torch.float64)
        self.assertEqual(options["batch_size"], 1)
        self.assertFalse(options["sync_dist"])
        self.assertTrue(options["on_epoch"])
        self.assertFalse(options["on_step"])

    def test_all_padding_accumulates_finite_zero_with_zero_population(self):
        """This test aims to verify that an all-padding rank participates without metric weight.

        Test ID: DPAD05
        Given: Three padding entries including zero-norm targets.
        When: Evaluate the padding-only test batch before global epoch reduction.
        Expect: Both local metric sums and the local population remain finite zeros.
        Why: More ranks than trajectories must neither divide by zero nor count repeats.
        """
        batch = masked_batch()
        batch["valid"].fill_(False)
        model, _, _, totals = evaluate_masked(batch, role="test", finish=False)
        self.assertEqual([inputs.shape[0] for inputs in model.inputs], [3, 3])
        torch.testing.assert_close(totals, torch.zeros(3, dtype=torch.float64))

    def test_masked_batch_preserves_static_conditioning_at_each_step(self):
        """This test aims to verify that masked evaluation preserves static model conditioning.

        Test ID: DPAD06
        Given: Three distinct static values accompanying a normalized two-channel batch.
        When: Forecast two steps with a validity mask.
        Expect: Every model input retains static values seven, eight and nine unchanged.
        Why: Padding metadata must not normalize, remove or reorder the spatial mask.
        """
        batch = masked_batch(static=True)
        model, _, _, _ = evaluate_masked(batch)
        expected = torch.tensor([7.0, 8.0, 9.0])
        for inputs in model.inputs:
            torch.testing.assert_close(inputs[:, -1, 0, 0], expected)

    def test_validity_mask_rejects_nonboolean_values(self):
        """This test aims to verify that evaluation requires boolean validity values.

        Test ID: DPAD07
        Given: Integer or floating values instead of a boolean validity tensor.
        When: Evaluate each malformed batch.
        Expect: An error identifies evaluation validity as requiring a boolean tensor.
        Why: Numeric indexing must not silently select a different scientific population.
        """
        for valid in (torch.tensor([1, 0, 1]), torch.tensor([1.0, 0.0, 1.0])):
            with self.subTest(dtype=valid.dtype):
                batch = masked_batch()
                batch["valid"] = valid
                with self.assertRaisesRegex((TypeError, ValueError), "valid.*boolean"):
                    evaluate_masked(batch)

    def test_validity_mask_rejects_nonvector_shapes(self):
        """This test aims to verify that evaluation requires one validity value per trajectory.

        Test ID: DPAD08
        Given: Scalar, column-vector or wrong-length boolean validity tensors.
        When: Evaluate each malformed batch.
        Expect: An error requires one validity entry per trajectory.
        Why: Broadcasting or truncating validity would silently change held-out membership.
        """
        for valid in (
            torch.tensor(True),
            torch.ones(3, 1, dtype=torch.bool),
            torch.ones(2, dtype=torch.bool),
        ):
            with self.subTest(shape=tuple(valid.shape)):
                batch = masked_batch()
                batch["valid"] = valid
                with self.assertRaisesRegex(ValueError, "valid.*one entry"):
                    evaluate_masked(batch)

    def test_zero_global_population_is_rejected(self):
        """This test aims to verify that evaluation rejects an entirely empty real population.

        Test ID: DPAD15
        Given: A single-process epoch whose entries are all marked as padding.
        When: Finish evaluation after forwarding the local placeholders.
        Expect: A ValueError requires at least one valid trajectory.
        Why: A globally empty population has no scientific mean and must not produce NaN.
        """
        batch = masked_batch()
        batch["valid"].fill_(False)
        with self.assertRaisesRegex(ValueError, "at least one valid trajectory"):
            evaluate_masked(batch)


class DistributedPaddingTests(unittest.TestCase):
    def assert_metrics_match(self, actual, count, role):
        for metric, expected in analytic_metrics(count).items():
            self.assertAlmostEqual(actual[f"{role}/{metric}"], expected, places=6)

    def test_two_rank_validation_excludes_repeated_trajectory(self):
        """This test aims to verify that real distributed validation ignores repeated padding.

        Test ID: DPAD09
        Given: Three distinct held-out trajectories and two CPU ranks.
        When: Validate with a per-rank batch size of two.
        Expect: MSE and physical relative L2 match the three-trajectory analytic means.
        Why: Padding the split to four entries must not weight the first trajectory twice.
        """
        require_local_network(self)
        actual = distributed_metrics(3, role="val", batch_size=2)
        self.assert_metrics_match(actual, 3, "val")

    def test_two_rank_validation_handles_rank_with_only_padding(self):
        """This test aims to verify that real distributed validation handles an empty real rank.

        Test ID: DPAD10
        Given: One validation trajectory distributed over two CPU ranks.
        When: Validate both equally sized padded rank workloads.
        Expect: Finite synchronized errors equal that single real trajectory's errors.
        Why: A zero-population rank must join reduction without bias or deadlock.
        """
        require_local_network(self)
        actual = distributed_metrics(1, role="val", batch_size=2)
        self.assert_metrics_match(actual, 1, "val")

    def test_two_rank_test_excludes_repeated_trajectory(self):
        """This test aims to verify that real distributed testing ignores repeated padding.

        Test ID: DPAD11
        Given: Three distinct test trajectories and two CPU ranks.
        When: Test with a per-rank batch size of two.
        Expect: Both test metrics match independently calculated three-trajectory means.
        Why: Final scientific scores must have exactly the official test population.
        """
        require_local_network(self)
        actual = distributed_metrics(3, role="test", batch_size=2)
        self.assert_metrics_match(actual, 3, "test")

    def test_two_rank_test_handles_rank_with_only_padding(self):
        """This test aims to verify that real distributed testing handles an empty real rank.

        Test ID: DPAD12
        Given: One test trajectory and two CPU ranks.
        When: Compute test metrics while one rank forwards padding only.
        Expect: Finite metrics equal the single trajectory's analytic errors.
        Why: Test splits smaller than device count must remain usable and unbiased.
        """
        require_local_network(self)
        actual = distributed_metrics(1, role="test", batch_size=2)
        self.assert_metrics_match(actual, 1, "test")

    def test_two_rank_validation_weights_partial_final_batches(self):
        """This test aims to verify that distributed validation weights partial batches correctly.

        Test ID: DPAD13
        Given: Five validation trajectories, two ranks and batch size two per rank.
        When: Reduce the full batches and final single-entry batches.
        Expect: Both metrics match five-trajectory means rather than batch means.
        Why: Final padding and partial batches must both contribute their real counts.
        """
        require_local_network(self)
        actual = distributed_metrics(5, role="val", batch_size=2)
        self.assert_metrics_match(actual, 5, "val")

    def test_best_checkpoint_uses_unpadded_validation_score(self):
        """This test aims to verify that checkpoint selection receives unpadded validation metrics.

        Test ID: DPAD14
        Given: Two CPU ranks, three validation trajectories and negligible model updates.
        When: Fit one epoch and save the best checkpoint by physical relative L2.
        Expect: Its recorded best score equals the three-trajectory analytic mean.
        Why: Padding must not silently change the criterion selecting model weights.
        """
        require_local_network(self)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = ModelCheckpoint(
                dirpath=directory,
                filename="best",
                monitor="val/relative_l2_full",
                mode="min",
                save_top_k=1,
            )
            module = RolloutTraining(
                LastFrameScale(),
                loss="mse",
                checkpoint_steps=False,
                normalization_scale=torch.tensor([2.0]),
                learning_rate=1e-30,
            )
            run = trainer(
                devices=2,
                strategy="ddp_fork",
                enable_checkpointing=True,
                callbacks=[checkpoint],
            )
            run.fit(
                module,
                datamodule=TrajectoryData(
                    padding_case(3), batch_size=2, workers=0, seed=17
                ),
            )
            saved = torch.load(Path(directory) / "best.ckpt", weights_only=False)
        state = next(
            value
            for key, value in saved["callbacks"].items()
            if key.startswith("ModelCheckpoint")
        )
        expected = analytic_metrics(3)["relative_l2_full"]
        self.assertAlmostEqual(state["best_model_score"].item(), expected, places=6)

    def test_two_rank_training_pads_multiple_start_windows_each_epoch(self):
        """This test aims to verify that distributed sliding-window training pads uneven windows.

        Test ID: DPAD16
        Given: Three four-frame trajectories, history one, rollout one and two CPU ranks.
        When: Fit two epochs with batch size two while validating a singleton split.
        Expect: Each epoch has all nine windows plus one repeat, five per rank and six total updates.
        Why: Multi-start padding must preserve coverage, epoch shuffling and synchronized updates.
        """
        require_local_network(self)
        case = eager_case(frames=4, history=1, counts=(3, 1, 1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "padded-epochs.json"
            run = trainer(
                devices=2,
                strategy="ddp_fork",
                max_epochs=2,
                callbacks=[RecordPaddedTraining(path)],
            )
            run.fit(
                RolloutTraining(
                    LastFrameScale(),
                    loss="mse",
                    checkpoint_steps=False,
                    normalization_scale=torch.tensor([2003.0]),
                ),
                datamodule=TrajectoryData(
                    case, batch_size=2, workers=0, seed=17, rollout_steps=1
                ),
            )
            recorded = json.loads(path.read_text())
        self.assertEqual(recorded["global_step"], 6)
        self.assertEqual(len(recorded["epochs"]), 2)
        for epoch in recorded["epochs"]:
            self.assertEqual([len(rank) for rank in epoch], [5, 5])
            indices = [index for rank in epoch for index in rank]
            self.assertEqual(sorted(set(indices)), list(range(9)))
            self.assertEqual(
                sorted(indices.count(index) for index in range(9)), [1] * 8 + [2]
            )
        self.assertNotEqual(recorded["epochs"][0], recorded["epochs"][1])
        self.assertEqual(len(recorded["weights"]), 2)
        self.assertTrue(all(math.isfinite(weight) for weight in recorded["weights"]))
        self.assertAlmostEqual(*recorded["weights"], places=7)
        self.assertTrue(math.isfinite(recorded["metrics"]["val/relative_l2_full"]))


if __name__ == "__main__":
    unittest.main()
