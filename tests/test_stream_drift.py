"""Check the learned uniform component of periodic stream-function warps."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from operatorbench.layers import StreamWarp, periodic_sample


class StreamDriftTests(unittest.TestCase):
    def test_learned_xy_drifts_translate_a_periodic_field(self):
        """A fractional column and a whole row shift compose through both flow heads."""
        height, width = 6, 8
        field = torch.arange(height * width, dtype=torch.float32).reshape(
            1, 1, height, width
        )
        warp = StreamWarp(1, flows=2, modes=2, sigma=0.5, steps=4)
        # Pull back from half a pixel to the right and one pixel above.
        offsets = torch.tensor([[1 / (width - 1), 0], [0, -2 / (height - 1)]])
        with torch.no_grad():
            warp.drift.bias.copy_(offsets.flatten())
            mapping, velocities = warp(field)
        for velocity, offset in zip(velocities, offsets, strict=True):
            expected = offset.reshape(1, 2, 1, 1).expand_as(velocity)
            torch.testing.assert_close(velocity, expected, rtol=0, atol=1e-6)
        row_shifted = torch.roll(field, 1, -2)
        expected = (row_shifted + torch.roll(row_shifted, -1, -1)) / 2
        torch.testing.assert_close(
            periodic_sample(field, mapping), expected, rtol=0, atol=2e-5
        )

    def test_drift_depends_on_each_examples_pooled_history(self):
        """Independent flow heads receive the spatial mean of each sample's features."""
        warp = StreamWarp(1, flows=2, width=1, modes=2, layers=1, sigma=0.5)
        # Pass the input through the pointwise path to get a known pooled feature.
        with torch.no_grad():
            warp.lift.weight.zero_()
            warp.lift.weight[0, 0].fill_(1)
            warp.lift.bias.zero_()
            warp.spec[0].w1.zero_()
            warp.spec[0].w2.zero_()
            warp.pw[0].weight.fill_(1)
            warp.pw[0].bias.zero_()
            coefficients = torch.tensor([[1.0, -2.0], [0.25, 3.0]])
            warp.drift.weight.copy_(coefficients.reshape(4, 1))
            field = torch.arange(48, dtype=torch.float32).reshape(1, 1, 6, 8)
            histories = torch.cat((field, -field), dim=0)
            velocities = warp.velocities(histories)

        for velocity, coefficient in zip(velocities, coefficients, strict=True):
            expected = histories.mean(dim=(-1, -2), keepdim=True) * coefficient.reshape(
                1, 2, 1, 1
            )
            torch.testing.assert_close(velocity, expected.expand_as(velocity))

    def test_transport_loss_trains_both_drift_components_from_identity(self):
        """A forecast loss backpropagates through the periodic sampler and both maps."""
        torch.manual_seed(312)
        warp = StreamWarp(1, flows=2, width=3, modes=2, sigma=0.5, steps=3)
        field = torch.arange(48, dtype=torch.float32).reshape(1, 1, 6, 8)
        mapping, velocities = warp(field)
        for velocity in velocities:
            torch.testing.assert_close(
                velocity, torch.zeros_like(velocity), rtol=0, atol=0
            )
        prediction = periodic_sample(field, mapping, mode="bicubic")
        # This interior sample lies on a ramp with nonzero x and y derivatives.
        (prediction[0, 0, 2, 3] - field[0, 0, 1, 2]).square().backward()
        for parameter in (warp.drift.weight, warp.drift.bias):
            gradients = parameter.grad.reshape(4, -1)
            self.assertTrue(torch.isfinite(gradients).all())
            self.assertTrue((gradients.abs().sum(dim=1) > 0).all())

    def test_legacy_checkpoint_restores_zero_drift_and_original_map(self):
        """Restore versioned and unversioned stream-only weights under a module prefix."""
        torch.manual_seed(441)
        original = torch.nn.ModuleDict({"warp": StreamWarp(1, modes=2, sigma=0.5)})
        field = torch.randn(1, 1, 8, 8)
        with torch.no_grad():
            original["warp"].proj[-1].weight.normal_(0, 0.02)
            expected_map, _ = original["warp"](field)
        legacy = original.state_dict()
        del legacy["warp.drift.weight"], legacy["warp.drift.bias"]
        legacy._metadata["warp"]["version"] = 1
        del legacy._metadata["warp.drift"]

        for label, state in (("version 1", legacy), ("plain dict", dict(legacy))):
            with self.subTest(state=label):
                target = torch.nn.ModuleDict({"warp": StreamWarp(1, modes=2, sigma=0.5)})
                with torch.no_grad():
                    target["warp"].drift.weight.fill_(0.5)
                    target["warp"].drift.bias.fill_(-0.5)
                    target.load_state_dict(state, strict=True)
                    actual_map, _ = target["warp"](field)
                torch.testing.assert_close(actual_map, expected_map, rtol=0, atol=0)
                for parameter in target["warp"].drift.parameters():
                    self.assertEqual(torch.count_nonzero(parameter).item(), 0)

    def test_current_checkpoint_round_trip_preserves_learned_drift(self):
        """Both drift tensors survive a strict load into a fresh warp."""
        source = StreamWarp(1, modes=2, sigma=0.5)
        target = StreamWarp(1, modes=2, sigma=0.5)
        with torch.no_grad():
            source.drift.weight.uniform_(0.2, 0.3)
            source.drift.bias.uniform_(-0.3, -0.2)
        target.load_state_dict(source.state_dict(), strict=True)
        torch.testing.assert_close(target.drift.weight, source.drift.weight)
        torch.testing.assert_close(target.drift.bias, source.drift.bias)

    def test_partial_drift_states_are_rejected_by_strict_load(self):
        """Only an entirely absent legacy head can be reconstructed."""
        warp = StreamWarp(1, modes=2, sigma=0.5)
        cases = (
            (1, ("drift.weight",)),
            (1, ("drift.bias",)),
            (2, ("drift.weight",)),
            (2, ("drift.bias",)),
            (2, ("drift.weight", "drift.bias")),
        )
        for version, missing in cases:
            with self.subTest(missing=missing, version=version):
                state = warp.state_dict()
                state._metadata[""]["version"] = version
                for key in missing:
                    del state[key]
                with self.assertRaisesRegex(RuntimeError, "drift"):
                    warp.load_state_dict(state, strict=True)


if __name__ == "__main__":
    unittest.main()
