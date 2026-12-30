"""Check LSNO composition against the full-protocol reference model."""

from copy import deepcopy
from pathlib import Path
import socket
import sys
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    import lightning as L
except ImportError:
    L = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "lsno-bench-github" / "lsno-bench")
)

from lsno_bench import models as reference
from operatorbench.models import LSNO


def reference_from_model(model, grid_size, train_grid_size=None):
    """Construct the full-protocol reference and copy the model parameters."""
    expected = reference.LSNO(
        T_in=model.history,
        V=model.channels_per_frame,
        n=grid_size,
        n_train=train_grid_size,
        core_width=3,
        core_layers=2,
        K=2,
        sigma=0.7,
        w_align=model.w_align,
        w_v=model.w_v,
    )
    legacy_warp = {
        key: value for key, value in model.warp.state_dict().items()
        if not key.startswith("drift.")
    }
    expected.warp.load_state_dict(legacy_warp)
    expected.core.lift.load_state_dict(model.core.lift.state_dict())
    expected.core.w.load_state_dict(model.core.w.state_dict())
    expected.core.proj.load_state_dict(model.core.proj.state_dict())
    with torch.no_grad():
        for layer, ref_layer in zip(model.core.spec, expected.core.spec):
            ref_layer.M.copy_(layer.weight)
    return expected


def matching_models(grid_size=16, train_grid_size=None):
    """Build nonzero models with the original reference shearlet basis."""
    torch.manual_seed(201)
    actual = LSNO(
        3,
        2,
        grid_size,
        train_grid_size=train_grid_size,
        core_width=3,
        core_layers=2,
        warp_sigma=0.7,
        w_align=0.2,
        w_v=0.001,
    )
    for layer in actual.core.spec:
        layer.set_extra_state(
            {"reference_size": layer.reference_size, "shears": layer.shears}
        )
    with torch.no_grad():
        actual.warp.proj[-1].weight.normal_(0, 0.01)
        actual.warp.proj[-1].bias.normal_(0, 0.01)
        actual.core.proj[-1].weight.normal_(0, 0.1)
        actual.core.proj[-1].bias.normal_(0, 0.1)
    return actual, reference_from_model(actual, grid_size, train_grid_size)


def training_loss(model, history, target):
    """Combine the per-sample relative prediction and alignment losses and velocity penalty."""
    prediction, auxiliary = model(history)
    target_norm = target.flatten(1).norm(dim=1)
    prediction_loss = (prediction - target).flatten(1).norm(dim=1) / target_norm
    alignment_loss = (auxiliary["z_last"] - target).flatten(1).norm(dim=1) / target_norm
    return (
        prediction_loss.mean()
        + model.w_align * alignment_loss.mean()
        + auxiliary["reg"]
    )


if L is not None:

    class LightningLSNO(L.LightningModule):
        """Train a nontrivial LSNO to check synchronization across two workers."""

        def __init__(self):
            super().__init__()
            self.model = LSNO(
                2,
                1,
                8,
                core_width=2,
                core_layers=1,
                warp_flows=1,
                warp_width=2,
                warp_modes=2,
                warp_layers=1,
                warp_sigma=0.5,
                warp_steps=1,
                warp_scale=2.0,
            )
            with torch.no_grad():
                self.model.warp.proj[-1].weight.normal_(0, 0.1)
                self.model.core.proj[-1].weight.normal_(0, 0.1)
            self.register_buffer(
                "initial_shearlet", self.model.core.spec[0].weight.detach().clone()
            )
            self.register_buffer(
                "initial_fourier",
                torch.view_as_real(self.model.warp.spec[0].w1.detach()).clone(),
            )

        def training_step(self, batch, batch_idx):
            x, target = batch
            prediction, auxiliary = self.model(x)
            return (prediction - target).square().mean() + auxiliary["reg"]

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

        def on_train_end(self):
            weights = (
                self.model.core.spec[0].weight.detach(),
                torch.view_as_real(self.model.warp.spec[0].w1.detach()),
            )
            for weight, initial in zip(
                weights, (self.initial_shearlet, self.initial_fourier)
            ):
                gathered = self.all_gather(weight)
                torch.testing.assert_close(gathered[0], gathered[1])
                if torch.equal(gathered[0], initial):
                    raise AssertionError("a spectral weight did not update")


class LSNOTests(unittest.TestCase):
    def test_training_grid_defaults_to_current_grid(self):
        """This test aims to verify that LSNO defaults train_grid_size to grid_size.

        Test ID: LM21
        Given: An 8x8 model with no explicit training grid.
        When: Construct the model.
        Expect: Its training grid is 8.
        Why: A model trained and evaluated at the same resolution needs only one grid setting.
        """
        model = LSNO(1, 1, grid_size=8, core_width=2, core_layers=1, warp_modes=2)
        self.assertEqual(model.train_grid_size, 8)

    def test_grid_size_requires_integer(self):
        """This test aims to verify that LSNO rejects a noninteger grid_size.

        Test ID: LM22
        Given: An inference grid size of True or 8.0.
        When: Construct the model.
        Expect: TypeError names grid_size.
        Why: Spatial resolution must be an explicit integer.
        """
        for grid in (True, 8.0):
            with (
                self.subTest(grid=grid),
                self.assertRaisesRegex(TypeError, "grid_size"),
            ):
                LSNO(1, 1, grid_size=grid)

    def test_grid_size_has_minimum_size(self):
        """This test aims to verify that LSNO rejects an grid_size below two.

        Test ID: LM23
        Given: An inference grid size of one.
        When: Construct the model.
        Expect: ValueError names grid_size.
        Why: Periodic spatial grids must contain at least two points per axis.
        """
        with self.assertRaisesRegex(ValueError, "grid_size"):
            LSNO(1, 1, grid_size=1)

    def test_training_grid_requires_integer(self):
        """This test aims to verify that LSNO rejects a noninteger train_grid_size.

        Test ID: LM24
        Given: A training grid size of True or 8.0.
        When: Construct the model.
        Expect: TypeError names train_grid_size.
        Why: The grid that defines learned shearlet statistics must be an explicit integer.
        """
        for grid in (True, 8.0):
            with (
                self.subTest(grid=grid),
                self.assertRaisesRegex(TypeError, "train_grid_size"),
            ):
                LSNO(1, 1, grid_size=8, train_grid_size=grid)

    def test_training_grid_has_minimum_size(self):
        """This test aims to verify that LSNO rejects a train_grid_size below two.

        Test ID: LM25
        Given: A training grid size of one.
        When: Construct the model.
        Expect: ValueError names train_grid_size.
        Why: Shearlet reference frequencies require a grid of at least two points per axis.
        """
        with self.assertRaisesRegex(ValueError, "train_grid_size"):
            LSNO(1, 1, grid_size=8, train_grid_size=1)

    def test_channels_per_frame_keyword_controls_output_channels(self):
        """This test aims to verify that LSNO uses channels_per_frame as the number of output channels.

        Test ID: LM20
        Given: Two history frames with two field components each on an 8x8 grid.
        When: Construct LSNO with channels_per_frame=2 and predict from four channels.
        Expect: The prediction contains two channels for the next frame.
        Why: The model must return one predicted value for each field component.
        """
        model = LSNO(
            history=2,
            channels_per_frame=2,
            grid_size=8,
            core_width=2,
            core_layers=1,
            warp_modes=2,
            warp_steps=1,
        )
        prediction, _ = model(torch.randn(1, 4, 8, 8))
        self.assertEqual(prediction.shape, (1, 2, 8, 8))

    def test_initial_prediction_is_latest_frame(self):
        """This test aims to verify that LSNO initially predicts the latest input frame.

        Test ID: LM01
        Given: A new model with three history frames and two variables on an 8x8 grid.
        When: Predict from a six-channel input.
        Expect: The two output channels equal the last two input channels within interpolation tolerance.
        Why: The warp starts at identity and the final correction projection starts at zero.
        """
        model = LSNO(3, 2, 8, core_width=2, core_layers=1, warp_modes=2, warp_steps=1)
        history = torch.randn(2, 6, 8, 8)
        prediction, _ = model(history)
        torch.testing.assert_close(prediction, history[:, -2:], rtol=2e-5, atol=3e-6)

    def test_initial_velocity_penalty_is_zero(self):
        """This test aims to verify that LSNO initially returns a zero velocity penalty.

        Test ID: LM02
        Given: A new model and an 8x8 input.
        When: Inspect the auxiliary regularization value.
        Expect: The scalar is zero.
        Why: The initial stream functions produce zero velocities.
        """
        model = LSNO(1, 1, 8, core_width=2, core_layers=1, warp_modes=2, warp_steps=1)
        _, auxiliary = model(torch.randn(1, 1, 8, 8))
        self.assertEqual(auxiliary["reg"].item(), 0)

    def test_prediction_matches_reference(self):
        """This test aims to verify that LSNO matches the reference one-step prediction.

        Test ID: LM03
        Given: Matching nonzero models and three history frames of two variables on a 16x16 grid.
        When: Predict the next frame.
        Expect: Predictions agree within float32 tolerance.
        Why: Transport, periodic features, shearlet blocks and the residual must compose correctly.
        """
        actual, expected = matching_models()
        history = torch.randn(1, 6, 16, 16)
        torch.testing.assert_close(
            actual(history)[0], expected(history)[0], rtol=2e-5, atol=2e-6
        )

    def test_transported_latest_frame_matches_reference(self):
        """This test aims to verify that LSNO exposes the reference transported latest frame.

        Test ID: LM04
        Given: Matching nonzero models and a six-channel history on a 16x16 grid.
        When: Inspect z_last in each auxiliary result.
        Expect: The two transported latest frames agree within float32 tolerance.
        Why: The training alignment term must use the same transported target variables.
        """
        actual, expected = matching_models()
        history = torch.randn(1, 6, 16, 16)
        torch.testing.assert_close(
            actual(history)[1]["z_last"],
            expected(history)[1]["z_last"],
            rtol=2e-5,
            atol=2e-6,
        )

    def test_velocity_penalty_matches_reference(self):
        """This test aims to verify that LSNO computes the reference velocity penalty.

        Test ID: LM05
        Given: Matching nonzero models with velocity coefficient 0.001.
        When: Inspect the auxiliary reg scalar for the same 16x16 history.
        Expect: Both penalties agree within float32 tolerance.
        Why: The training objective needs the reference velocity coefficient and reduction.
        """
        actual, expected = matching_models()
        history = torch.randn(1, 6, 16, 16)
        torch.testing.assert_close(
            actual(history)[1]["reg"], expected(history)[1]["reg"], rtol=2e-5, atol=2e-8
        )

    def test_input_gradient_matches_reference(self):
        """This test aims to verify that LSNO produces the reference input gradient.

        Test ID: LM06
        Given: Matching nonzero models and separate copies of a six-channel 16x16 history.
        When: Backpropagate the squared prediction sum through each model.
        Expect: Input gradients agree within float32 tolerance.
        Why: Rollout training depends on gradients through the full prediction and transport path.
        """
        actual, expected = matching_models()
        history = torch.randn(1, 6, 16, 16, requires_grad=True)
        other = history.detach().clone().requires_grad_()
        actual(history)[0].square().sum().backward()
        expected(other)[0].square().sum().backward()
        torch.testing.assert_close(history.grad, other.grad, rtol=1e-4, atol=1e-5)

    def test_shearlet_gradient_matches_reference(self):
        """This test aims to verify that LSNO produces the reference shearlet weight gradient.

        Test ID: LM07
        Given: Matching nonzero models and a six-channel 16x16 history.
        When: Backpropagate the squared prediction sum through each model.
        Expect: The first shearlet layer's weight gradients agree within float32 tolerance.
        Why: The correction must train its spectral channel mixers like the reference.
        """
        actual, expected = matching_models()
        history = torch.randn(1, 6, 16, 16)
        actual(history)[0].square().sum().backward()
        expected(history)[0].square().sum().backward()
        torch.testing.assert_close(
            actual.core.spec[0].weight.grad,
            expected.core.spec[0].M.grad,
            rtol=1e-4,
            atol=1e-5,
        )

    def test_warp_gradient_matches_reference(self):
        """This test aims to verify that LSNO produces the reference warp projection gradient.

        Test ID: LM08
        Given: Matching nonzero models and a six-channel 16x16 history.
        When: Backpropagate the squared prediction sum through each model.
        Expect: Gradients of the final stream projection agree within float32 tolerance.
        Why: Both the transported residual and correction must train the transport map correctly.
        """
        actual, expected = matching_models()
        history = torch.randn(1, 6, 16, 16)
        actual(history)[0].square().sum().backward()
        expected(history)[0].square().sum().backward()
        torch.testing.assert_close(
            actual.warp.proj[-1].weight.grad,
            expected.warp.proj[-1].weight.grad,
            rtol=1e-4,
            atol=1e-5,
        )

    def test_adam_update_matches_reference(self):
        """This test aims to verify that LSNO matches a reference Adam update.

        Test ID: LM18
        Given: Matching nonzero models, one history, a target and matching Adam optimizers.
        When: Update each model with prediction, alignment and velocity losses.
        Expect: The updated shearlet and stream projection weights agree within float32 tolerance.
        Why: A matching forward pass must also lead to the same training update.
        """
        actual, expected = matching_models()
        history = torch.randn(1, 6, 16, 16)
        target = torch.randn(1, 2, 16, 16)
        for model in (actual, expected):
            optimizer = torch.optim.Adam(
                model.parameters(), lr=0.001, weight_decay=0.0001
            )
            training_loss(model, history, target).backward()
            optimizer.step()
        torch.testing.assert_close(
            actual.core.spec[0].weight, expected.core.spec[0].M, rtol=1e-4, atol=1e-6
        )
        torch.testing.assert_close(
            actual.warp.proj[-1].weight,
            expected.warp.proj[-1].weight,
            rtol=1e-4,
            atol=1e-6,
        )

    def test_fits_small_fixed_batch(self):
        """This test aims to verify that LSNO can reduce prediction loss on a fixed batch.

        Test ID: LM19
        Given: Two fixed 8x8 histories and targets shifted one pixel horizontally.
        When: Optimize the model for 20 Adam steps on that batch.
        Expect: Mean squared prediction error decreases.
        Why: The complete warp and shearlet model needs a basic learning sanity check.
        """
        torch.manual_seed(203)
        model = LSNO(
            2,
            1,
            8,
            core_width=3,
            core_layers=2,
            warp_flows=1,
            warp_width=2,
            warp_modes=2,
            warp_layers=1,
            warp_steps=1,
        )
        history = torch.randn(2, 2, 8, 8)
        target = torch.roll(history[:, -1:], 1, -1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        initial = (model(history)[0] - target).square().mean().item()
        for _ in range(20):
            optimizer.zero_grad()
            loss = (model(history)[0] - target).square().mean()
            loss.backward()
            optimizer.step()
        final = (model(history)[0] - target).square().mean().item()
        self.assertLess(final, initial)

    def test_warp_only_skips_core(self):
        """This test aims to verify that LSNO does not evaluate its core in warp-only mode.

        Test ID: LM09
        Given: A model in warp-only mode and a core observed for calls.
        When: Predict from a history.
        Expect: The core is not called and the prediction is z_last.
        Why: Transport pretraining must not train or depend on the correction network.
        """
        model = LSNO(1, 1, 8, core_width=2, core_layers=1, warp_modes=2, warp_steps=1)
        model.warp_only = True
        with patch.object(
            model.core, "forward", side_effect=AssertionError("core was called")
        ) as core:
            prediction, auxiliary = model(torch.randn(1, 1, 8, 8))
        core.assert_not_called()
        self.assertIs(prediction, auxiliary["z_last"])

    def test_warp_only_matches_reference(self):
        """This test aims to verify that LSNO matches the reference during transport-only pretraining.

        Test ID: LM10
        Given: Matching nonzero models with warp_only enabled.
        When: Predict from the same six-channel history.
        Expect: Transport-only predictions agree within float32 tolerance.
        Why: Pretraining must optimize the same warped latest frame as joint training.
        """
        actual, expected = matching_models()
        actual.warp_only = expected.warp_only = True
        history = torch.randn(1, 6, 16, 16)
        torch.testing.assert_close(
            actual(history)[0], expected(history)[0], rtol=2e-5, atol=2e-6
        )

    def test_fine_grid_prediction_matches_reference(self):
        """This test aims to verify that LSNO transfers its weights to a finer grid.

        Test ID: LM11
        Given: Weights from a 16x16 model and a 32x32 model using the 16x16 reference grid.
        When: Load the weights and predict on the finer grid alongside the reference.
        Expect: The transferred predictions agree within float32 tolerance.
        Why: The shearlet basis and smoothing must use the training-grid conventions after transfer.
        """
        trained, _ = matching_models()
        fine = LSNO(
            3, 2, 32, train_grid_size=16, core_width=3, core_layers=2, warp_sigma=0.7
        )
        fine.load_state_dict(trained.state_dict())
        expected = reference_from_model(fine, 32, 16)
        history = torch.randn(1, 6, 32, 32)
        torch.testing.assert_close(
            fine(history)[0], expected(history)[0], rtol=2e-5, atol=4e-6
        )

    def test_incompatible_reference_grid_is_rejected_on_load(self):
        """This test aims to verify that LSNO rejects a checkpoint from a different reference grid.

        Test ID: LM12
        Given: Two models with the same current grid and different training reference grids.
        When: Load the first model's state into the second.
        Expect: RuntimeError reports incompatible shearlet construction settings.
        Why: Identical weight shapes do not make different reference statistics interchangeable.
        """
        first = LSNO(1, 1, 16, train_grid_size=16, core_width=2, core_layers=1)
        other = LSNO(1, 1, 16, train_grid_size=8, core_width=2, core_layers=1)
        with self.assertRaisesRegex(RuntimeError, "reference_size and shears"):
            other.load_state_dict(first.state_dict())

    def test_grid_mismatch_is_rejected(self):
        """This test aims to verify that LSNO rejects a history from the wrong grid.

        Test ID: LM13
        Given: An 8x8 model and a 10x10 input history.
        When: Predict a frame.
        Expect: ValueError reports the expected 8x8 spatial shape.
        Why: The shearlet basis was constructed for a specific grid.
        """
        model = LSNO(1, 1, 8, core_width=2, core_layers=1, warp_modes=2)
        with self.assertRaisesRegex(ValueError, "spatial shape"):
            model(torch.randn(1, 1, 10, 10))

    def test_history_must_be_positive(self):
        """This test aims to verify that LSNO rejects a nonpositive history length.

        Test ID: LM14
        Given: A history length of zero.
        When: Construct a model.
        Expect: ValueError requires a positive history.
        Why: A prediction needs at least one input frame.
        """
        with self.assertRaisesRegex(ValueError, "history"):
            LSNO(0, 1, 8)

    def test_nonfinite_velocity_weight_is_rejected(self):
        """This test aims to verify that LSNO rejects a nonfinite velocity coefficient.

        Test ID: LM15
        Given: A velocity coefficient of infinity.
        When: Construct a model.
        Expect: ValueError requires a finite coefficient.
        Why: An infinite coefficient would make the returned regularization nonfinite.
        """
        with self.assertRaisesRegex(ValueError, "w_v"):
            LSNO(1, 1, 8, w_v=float("inf"))

    def test_negative_velocity_weight_is_rejected(self):
        """This test aims to verify that LSNO rejects a negative velocity coefficient.

        Test ID: LM26
        Given: A velocity coefficient of -0.001.
        When: Construct a model.
        Expect: ValueError names w_v and requires a nonnegative coefficient.
        Why: A negative penalty rewards increasing velocity instead of regularizing it.
        """
        with self.assertRaisesRegex(ValueError, "w_v must be finite and nonnegative"):
            LSNO(1, 1, 8, w_v=-0.001)

    def test_negative_alignment_weight_is_rejected(self):
        """This test aims to verify that LSNO rejects a negative alignment coefficient.

        Test ID: LM27
        Given: An alignment coefficient of -0.2.
        When: Construct a model.
        Expect: ValueError names w_align and requires a nonnegative coefficient.
        Why: An invalid alignment objective must fail before launching training.
        """
        with self.assertRaisesRegex(
            ValueError, "w_align must be finite and nonnegative"
        ):
            LSNO(1, 1, 8, w_align=-0.2)

    def test_zero_velocity_weight_is_accepted(self):
        """This test aims to verify that LSNO accepts a disabled velocity penalty.

        Test ID: LM28
        Given: A velocity coefficient of zero on an 8x8 grid with two warp modes.
        When: Construct a model.
        Expect: Its velocity coefficient remains zero.
        Why: Turning off regularization is a valid experiment setting.
        """
        model = LSNO(1, 1, 8, warp_modes=2, w_v=0)
        self.assertEqual(model.w_v, 0.0)

    def test_zero_alignment_weight_is_accepted(self):
        """This test aims to verify that LSNO accepts a disabled alignment loss.

        Test ID: LM29
        Given: An alignment coefficient of zero on an 8x8 grid with two warp modes.
        When: Construct a model.
        Expect: Its alignment coefficient remains zero.
        Why: Joint training can use prediction loss without an alignment term.
        """
        model = LSNO(1, 1, 8, warp_modes=2, w_align=0)
        self.assertEqual(model.w_align, 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_prediction_matches_cpu(self):
        """This test aims to verify that LSNO produces matching predictions on CPU and CUDA.

        Test ID: LM16
        Given: A nonzero model and the same 16x16 history on CPU and CUDA.
        When: Predict on each device.
        Expect: The predictions agree within float32 tolerance.
        Why: Moving all warp and shearlet components to a GPU must preserve their behavior.
        """
        model, _ = matching_models()
        gpu = deepcopy(model).cuda()
        history = torch.randn(1, 6, 16, 16)
        torch.testing.assert_close(
            gpu(history.cuda())[0].cpu(), model(history)[0], rtol=2e-4, atol=2e-5
        )

    @unittest.skipUnless(L is not None, "Lightning is not installed")
    def test_lightning_distributed_training_synchronizes_weights(self):
        """This test aims to verify that Lightning can train LSNO on two workers.

        Test ID: LM17
        Given: Two CPU workers and a nonzero LSNO with both spectral components.
        When: Run one distributed Lightning training step.
        Expect: The shearlet and Fourier weights update and agree across workers.
        Why: Multi-device training must synchronize both model components.
        """
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
                pass
        except PermissionError:
            self.skipTest("local networking is unavailable for distributed workers")
        torch.manual_seed(202)
        histories = torch.randn(4, 2, 8, 8)
        targets = torch.roll(histories[:, -1:], 1, -1)
        loader = DataLoader(TensorDataset(histories, targets), batch_size=1)
        trainer = L.Trainer(
            accelerator="cpu",
            devices=2,
            strategy="ddp_fork",
            max_steps=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(LightningLSNO(), train_dataloaders=loader)


if __name__ == "__main__":
    unittest.main()
