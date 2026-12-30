"""Check native LSNO Adam states across the addition of the drift head."""

from copy import deepcopy
import unittest

import torch

from operatorbench.models import LSNO
from operatorbench.training.rollout_training import RolloutTraining
from operatorbench.training.transport_pretraining import TransportPretraining


def stage(stage_type):
    model = LSNO(
        2, 1, 8, core_width=2, core_layers=1, shears=[],
        warp_width=2, warp_modes=2, warp_layers=1, warp_sigma=0.5,
    )
    return stage_type(model, loss="mse")


def optimizer(stage):
    configured = stage.configure_optimizers()
    return configured["optimizer"] if isinstance(configured, dict) else configured


class DriftOptimizerTests(unittest.TestCase):
    def test_legacy_moments_follow_every_original_parameter_in_both_stages(self):
        for stage_type in (RolloutTraining, TransportPretraining):
            with self.subTest(stage=stage_type.__name__):
                old = stage(stage_type)
                del old.model.warp.drift
                previous = optimizer(old)
                # Distinct gradients also catch swaps between same-shaped weights.
                for index, param in enumerate(previous.param_groups[0]["params"]):
                    param.grad = torch.full_like(param, index + 1)
                previous.step()
                previous.param_groups[0]["lr"] = 0.0003
                state = old.state_dict()
                state._metadata["model.warp"]["version"] = 1
                checkpoint = {
                    "state_dict": state,
                    "optimizer_states": [deepcopy(previous.state_dict())],
                }

                new = stage(stage_type)
                current = optimizer(new)
                new.on_load_checkpoint(checkpoint)
                new.load_state_dict(checkpoint["state_dict"])
                current.load_state_dict(checkpoint["optimizer_states"][0])
                self.assertEqual(current.param_groups[0]["lr"], 0.0003)
                restored = dict(new.named_parameters())
                for name, param in old.named_parameters():
                    if param in previous.state:
                        torch.testing.assert_close(
                            current.state[restored[name]], previous.state[param], msg=name,
                        )
                for param in new.model.warp.drift.parameters():
                    self.assertNotIn(param, current.state)
                    param.grad = torch.ones_like(param)
                current.step()
                for param in new.model.warp.drift.parameters():
                    self.assertEqual(current.state[param]["step"].item(), 1)
                    self.assertTrue(torch.any(param != 0))

    def test_modern_checkpoint_with_missing_drift_stays_invalid(self):
        module = stage(RolloutTraining)
        for keys in (("weight",), ("weight", "bias")):
            with self.subTest(keys=keys):
                state = module.state_dict()
                for key in keys:
                    del state["model.warp.drift." + key]
                saved = optimizer(module).state_dict()
                original_ids = list(saved["param_groups"][0]["params"])
                checkpoint = {"state_dict": state, "optimizer_states": [saved]}
                module.on_load_checkpoint(checkpoint)
                self.assertEqual(saved["param_groups"][0]["params"], original_ids)
                with self.assertRaisesRegex(RuntimeError, "drift.weight"):
                    module.load_state_dict(state)

    def test_malformed_legacy_optimizer_fails_before_inserting_drift_ids(self):
        module = stage(RolloutTraining)
        state = module.state_dict()
        state._metadata["model.warp"]["version"] = 1
        del state["model.warp.drift.weight"], state["model.warp.drift.bias"]
        saved = optimizer(module).state_dict()
        del saved["param_groups"][0]["params"][-3:]
        original_ids = list(saved["param_groups"][0]["params"])
        with self.assertRaisesRegex(ValueError, "legacy Adam parameter count"):
            module.on_load_checkpoint({"state_dict": state, "optimizer_states": [saved]})
        self.assertEqual(saved["param_groups"][0]["params"], original_ids)


if __name__ == "__main__":
    unittest.main()
