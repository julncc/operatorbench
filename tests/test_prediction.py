"""Check shared checkpoint restoration and physical-unit autoregression."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from operatorbench.inference.prediction import (
    predict_trajectory,
    restore_prediction_model,
)
from operatorbench.layers import StreamWarp


class Increment(torch.nn.Module):
    def forward(self, values):
        return values[:, 1:2] + 1


class StaticIncrement(torch.nn.Module):
    def forward(self, values):
        return values[:, 1:2] + values[:, 2:3] + 1


class PredictionTests(unittest.TestCase):
    def test_future_frames_do_not_enter_the_forecast(self):
        """This test aims to verify that predict_trajectory uses only observed frames.

        Test ID: PR01
        Given: Histories [2, 4] followed by three deliberately unrelated target values.
        When: Forecast with a model that adds one to the latest observed state.
        Expect: Both target choices produce exactly [5, 6, 7].
        Why: Plotting and evaluation must use autoregression without target leakage.
        """
        first = torch.tensor([2, 4, 100, 200, 300], dtype=torch.float32).reshape(
            5, 1, 1, 1
        )
        second = first.clone()
        second[2:] = -1000
        expected = np.array([5, 6, 7], dtype=np.float32).reshape(3, 1, 1, 1)
        for values in (first, second):
            with self.subTest(targets=values[2:].flatten().tolist()):
                actual = predict_trajectory(Increment(), "cpu", values, 2)
                np.testing.assert_array_equal(actual, expected)

    def test_static_fields_keep_their_units_at_every_step(self):
        """This test aims to verify that predict_trajectory scales only dynamic fields.

        Test ID: PR02
        Given: Latest physical value four, scale two and a binary two-by-two mask.
        When: Forecast three steps that add the static value plus one in training units.
        Expect: Every step adds four at mask one and two at mask zero in physical units.
        Why: Static conditioning must persist without normalization or boundary clamping.
        """
        values = torch.full((5, 2, 2, 1), 4.0)
        values[0] = 2
        static = torch.tensor([[0, 1], [1, 0]], dtype=torch.float32).unsqueeze(-1)
        expected = np.stack([4 + 2 * step * (static.numpy() + 1) for step in (1, 2, 3)])
        actual = predict_trajectory(
            StaticIncrement(),
            "cpu",
            values,
            2,
            normalization_scale=torch.tensor([2.0]),
            static_fields=static,
        )
        np.testing.assert_array_equal(actual, expected)

    def test_prediction_disables_gradient_recording(self):
        """This test aims to verify that predict_trajectory evaluates without autograd.

        Test ID: PR03
        Given: A model that records gradient mode during a two-step forecast.
        When: Predict from a tensor that requires gradients.
        Expect: Both model calls observe gradient recording disabled.
        Why: Reporting predictions must not retain training graphs or their memory.
        """
        modes = []

        class ObserveGradients(Increment):
            def forward(self, values):
                modes.append(torch.is_grad_enabled())
                return super().forward(values)

        values = torch.ones((4, 1, 1, 1), requires_grad=True)
        predict_trajectory(ObserveGradients(), "cpu", values, 2)
        self.assertEqual(modes, [False, False])


class PredictionCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "model.ckpt"

    def write_checkpoint(self, scale=None):
        state = {"model.weight": torch.tensor([[[[3.0]]]])}
        if scale is not None:
            state["normalization_scale"] = scale
        torch.save({"state_dict": state}, self.path)

    def test_restoration_loads_exact_operator_weights(self):
        """This test aims to verify that restore_prediction_model restores learned weights.

        Test ID: PR04
        Given: A checkpoint with one convolution weight equal to three.
        When: Restore a fresh one-channel convolution for CPU prediction.
        Expect: Input two produces exactly six and the returned model is in evaluation mode.
        Why: Shared evaluation must use trained weights without constructing a trainer.
        """
        self.write_checkpoint()
        model, scale = restore_prediction_model(
            torch.nn.Conv2d(1, 1, 1, bias=False),
            self.path,
            "cpu",
            normalization="none",
        )
        torch.testing.assert_close(
            model(torch.tensor([[[[2.0]]]])), torch.tensor([[[[6.0]]]])
        )
        self.assertFalse(model.training)
        self.assertIsNone(scale)

    def test_restoration_preserves_channel_scale_values(self):
        """This test aims to verify that restore_prediction_model keeps training scales.

        Test ID: PR05
        Given: A checkpoint declaring maximum-absolute channel scale four.
        When: Restore it for normalized prediction.
        Expect: The returned CPU scale equals exactly four.
        Why: Physical-unit evaluation must reuse fitted scales without refitting them.
        """
        self.write_checkpoint(torch.tensor([4.0]))
        _, scale = restore_prediction_model(
            torch.nn.Conv2d(1, 1, 1, bias=False),
            self.path,
            "cpu",
            normalization="max_abs",
        )
        torch.testing.assert_close(scale, torch.tensor([4.0]))

    def test_normalized_restoration_requires_a_scale(self):
        """This test aims to verify that restore_prediction_model rejects missing scales.

        Test ID: PR06
        Given: A normalized run whose checkpoint contains model weights but no scale.
        When: Restore that checkpoint for prediction.
        Expect: A ValueError identifies the absent scale and checkpoint path.
        Why: Saved-model comparison must not silently forecast in incorrect physical units.
        """
        self.write_checkpoint()
        with self.assertRaisesRegex(
            ValueError, "normalized model checkpoint has no scale"
        ):
            restore_prediction_model(
                torch.nn.Conv2d(1, 1, 1, bias=False),
                self.path,
                "cpu",
                normalization="max_abs",
            )

    def test_restoration_rejects_unusable_scale_values(self):
        """This test aims to verify that restore_prediction_model validates channel divisors.

        Test ID: PR07
        Given: Checkpoints with zero, negative, NaN or infinite channel scales.
        When: Restore each checkpoint for normalized prediction.
        Expect: A ValueError requires finite positive scales.
        Why: Invalid checkpoint metadata must fail before any prediction is plotted or scored.
        """
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(scale=value):
                self.write_checkpoint(torch.tensor([value]))
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    restore_prediction_model(
                        torch.nn.Conv2d(1, 1, 1, bias=False),
                        self.path,
                        "cpu",
                        normalization="max_abs",
                    )

    def test_restoration_rejects_missing_operator_weights(self):
        """This test aims to verify that restore_prediction_model retains strict weight loading.

        Test ID: PR08
        Given: A checkpoint with no model weight for a one-channel convolution.
        When: Restore the checkpoint into that convolution.
        Expect: PyTorch reports the missing weight instead of retaining random parameters.
        Why: A complete learned operator is required for a meaningful comparison.
        """
        torch.save({"state_dict": {}}, self.path)
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            restore_prediction_model(
                torch.nn.Conv2d(1, 1, 1, bias=False),
                self.path,
                "cpu",
                normalization="none",
            )

    def test_restoration_preserves_nested_warp_version(self):
        """A missing drift head is valid only for checkpoints predating it.

        Test ID: PR09
        """
        model = torch.nn.ModuleDict({"warp": StreamWarp(1, modes=2, sigma=0.5)})
        wrapper = torch.nn.ModuleDict({"model": model})
        state = wrapper.state_dict()
        del state["model.warp.drift.weight"], state["model.warp.drift.bias"]
        torch.save({"state_dict": state}, self.path)
        with self.assertRaisesRegex(RuntimeError, "warp.drift"):
            restore_prediction_model(model, self.path, "cpu", normalization="none")

        state._metadata["model.warp"]["version"] = 1
        del state._metadata["model.warp.drift"]
        torch.save({"state_dict": state}, self.path)
        with torch.no_grad():
            for parameter in model["warp"].drift.parameters():
                parameter.fill_(1)
        restored, _ = restore_prediction_model(
            model, self.path, "cpu", normalization="none"
        )
        for parameter in restored["warp"].drift.parameters():
            self.assertEqual(torch.count_nonzero(parameter).item(), 0)
