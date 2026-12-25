"""Exercise Well baseline conditioning through real HDF5 and FNO runner paths."""

from operatorbench.experiments import comparisons, run_data, run_models, runtime

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn

from datum.config import WellSourceConfig
from datum.sources.well import WellCollection
from operatorbench.inference import independent as evaluation
from operatorbench.data.case_data import load_source_case
from operatorbench.data.data_config import (
    CaseConfig,
    ForecastConfig,
    OfficialSplitConfig,
)
from operatorbench.inference.prediction import predict_trajectory
from operatorbench.experiments.experiment_config import load_experiment
from operatorbench.data.normalization import fit_trajectory_max_abs
from operatorbench.inference import saved_comparison as model_comparison


def write_helmholtz(path, offset):
    """Write two complex-pressure samples and a native boolean geometry mask."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = (
        1
        + offset
        + 20 * np.arange(2, dtype=np.float32)[:, None, None, None]
        + 3 * np.arange(5, dtype=np.float32)[None, :, None, None]
        + np.arange(6, dtype=np.float32).reshape(1, 1, 2, 3)
    )
    values[:, :, 0, 0] = np.nan
    mask = np.array([[False, True, True], [True, True, True]])
    with h5py.File(path, "w") as handle:
        handle.attrs.update(
            dataset_name="helmholtz_staircase",
            n_spatial_dims=2,
            n_trajectories=2,
            grid_type="cartesian",
        )
        dimensions = handle.create_group("dimensions")
        dimensions.attrs["spatial_dims"] = ["x", "y"]
        for name, coordinates in (
            ("time", np.arange(5, dtype=np.float64)),
            ("x", [-1.0, 1.0]),
            ("y", [-2.0, 0.0, 2.0]),
        ):
            dimension = dimensions.create_dataset(name, data=coordinates)
            dimension.attrs["sample_varying"] = False
        for name in ("t0_fields", "t1_fields", "t2_fields", "scalars"):
            group = handle.create_group(name)
            names = (
                ["pressure_re", "pressure_im", "mask"] if name == "t0_fields" else []
            )
            group.attrs["field_names"] = np.asarray(names, dtype=h5py.string_dtype())
            if name == "t0_fields":
                for field_name, field_values in (
                    ("pressure_re", values),
                    ("pressure_im", -2 * values),
                ):
                    field = group.create_dataset(field_name, data=field_values)
                    field.attrs.update(
                        sample_varying=True,
                        time_varying=True,
                        dim_varying=[True, True],
                    )
                field = group.create_dataset("mask", data=mask)
                field.attrs.update(
                    sample_varying=False,
                    time_varying=False,
                    dim_varying=[True, True],
                )
        handle.create_group("boundary_conditions")


def baseline_spec(root):
    """Create official role files with training extrema 38 and 76."""
    for native, offset in (("train", 0), ("valid", 100), ("test", 1000)):
        write_helmholtz(root / "raw" / "data" / native / "tiny.h5", offset)
    return CaseConfig(
        name="helmholtz",
        artifact_path=root / "artifacts",
        source=WellSourceConfig(
            source_id="helmholtz-fixture",
            dataset_id="baseline-fixture",
            dataset_name="helmholtz_staircase",
            data_path=root / "raw",
            nonfinite_policy="nan_to_num",
        ),
        split=OfficialSplitConfig(),
        folds=[0],
        task=ForecastConfig(
            fields=["pressure_re", "pressure_im"],
            static_fields=["mask"],
            history=2,
            frames=5,
        ),
    )


def raw_bytes(root):
    """Read exact native collection bytes independently of experiment metadata."""
    raw = root / "raw"
    return {
        str(path.relative_to(raw)): path.read_bytes()
        for path in raw.rglob("*")
        if path.is_file()
    }


def write_campaign(root, case):
    """Declare the smallest complete CPU FNO campaign with static conditioning."""
    snapshot = case.snapshot
    configuration = {
        "data": {
            "workers": 1,
            "cases": [
                {
                    "name": case.name,
                    "artifact_path": str(case.path),
                    "source": snapshot["source"],
                    "split": snapshot["split"],
                    "task": snapshot["task"],
                    "folds": [0],
                }
            ],
        },
        "models": {
            "fno": {
                "hidden_channels": 2,
                "n_modes": [2, 2],
                "n_layers": 1,
            }
        },
        "training": {
            "loss": "mse",
            "normalization": "max_abs",
            "epochs": 1,
            "batch_size": 2,
            "scheduler_step": 1,
        },
        "pretraining": {"enabled": False},
        "execution": {
            "accelerator": "cpu",
            "devices": 1,
            "strategy": "auto",
            "workers": 0,
        },
        "run": {"name": "well-baseline", "seed": 17, "test_checkpoint": "last"},
        "visualization": {"trajectories_per_role": 1},
    }
    path = root / "campaign.json"
    path.write_text(json.dumps(configuration), encoding="utf-8")
    return path


class LatestPressurePlusMask(nn.Module):
    """Read two latest dynamic channels and add the final static mask channel."""

    def forward(self, values):
        if values.shape[1] != 5:
            raise AssertionError("expected history2*pressure2 + mask1 input channels")
        return values[:, 2:4] + values[:, 4:5]


def expected_pressure(trajectory):
    """Return the analytic three-step physical prediction for scale [2,4]."""
    latest = trajectory.values[1]
    mask = trajectory.static_values
    increments = np.array([2.0, 4.0], dtype=np.float32)
    return np.stack([latest + step * mask * increments for step in (1, 2, 3)])


class WellBaselineSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="well-baseline-source-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.spec = baseline_spec(cls.root)
        cls.case = load_source_case(cls.spec, 0)

    def test_dynamic_and_static_trajectory_share_one_native_read(self):
        """This test aims to verify that SourceCase reads pressure and mask together.

        Test ID: WB01
        Given: Two pressure channels, a boolean mask and NaNs at its false cell.
        When: Read test trajectory one while observing native collection reads.
        Expect: One read yields five finite pressure frames, one float mask and values [1038,-2076].
        Why: Conditioning should not double HDF5 reads or leak nonfinite values to training.
        """
        original = WellCollection.read
        reads = []

        def observe(collection, identity):
            reads.append(identity)
            return original(collection, identity)

        with patch.object(WellCollection, "read", observe):
            case = load_source_case(self.spec, 0, expected=self.case.snapshot)
            values, static = case.trajectory("test", 1)
        self.assertEqual(reads, [self.case.membership.test[1].record_id])
        self.assertEqual(values.shape, (5, 2, 3, 2))
        self.assertEqual(static.shape, (2, 3, 1))
        self.assertEqual(static.dtype, torch.float32)
        self.assertTrue(torch.isfinite(values).all())
        torch.testing.assert_close(values[:, 0, 0], torch.zeros(5, 2))
        torch.testing.assert_close(values[4, 1, 2], torch.tensor([1038.0, -2076.0]))
        torch.testing.assert_close(
            static[..., 0], torch.tensor([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
        )

    def test_training_scales_exclude_static_and_heldout_values(self):
        """This test aims to verify that normalization fits only dynamic training channels.

        Test ID: WB02
        Given: Train pressure extrema 38 and 76, a binary mask and held-out extrema above 1000.
        When: Fit the explicit training dataset while observing collection reads.
        Expect: Exactly two train identities are read and the scale is [38,76].
        Why: Geometry adds an input channel without adding a target scale or held-out leakage.
        """
        original = WellCollection.read
        reads = []

        def observe(collection, identity):
            reads.append(identity)
            return original(collection, identity)

        with patch.object(WellCollection, "read", observe):
            case = load_source_case(self.spec, 0, expected=self.case.snapshot)
            scale = fit_trajectory_max_abs(
                case.train,
                membership=case.membership,
                layout=case.layout,
            )
        self.assertEqual(reads, [ref.record_id for ref in self.case.membership.train])
        torch.testing.assert_close(scale, torch.tensor([38.0, 76.0]), rtol=0, atol=0)

    def test_replay_rejects_changed_nonfinite_policy_before_read(self):
        """This test aims to verify that Well replay preserves its nonfinite value policy.

        Test ID: WB03
        Given: A saved nan_to_num case and an otherwise identical source using error policy.
        When: Replay while the native reader deliberately fails if invoked.
        Expect: The saved source declaration mismatch raises before any trajectory read.
        Why: Reinterpreting native NaNs would silently change the scientific training data.
        """
        changed = replace(
            self.spec, source=replace(self.spec.source, nonfinite_policy="error")
        )
        with patch.object(
            WellCollection, "read", side_effect=AssertionError("unexpected read")
        ) as read:
            with self.assertRaisesRegex(ValueError, "saved case source"):
                load_source_case(changed, 0, expected=self.case.snapshot)
        read.assert_not_called()

    def test_replay_rejects_changed_static_selection_before_read(self):
        """This test aims to verify that Well replay preserves selected conditioning fields.

        Test ID: WB04
        Given: A saved pressure-and-mask task and a task dropping the mask.
        When: Replay while the native reader deliberately fails if invoked.
        Expect: The saved task declaration mismatch raises before any trajectory read.
        Why: Removing geometry changes model input meaning even with unchanged role identities.
        """
        changed = replace(self.spec, task=replace(self.spec.task, static_fields=()))
        with patch.object(
            WellCollection, "read", side_effect=AssertionError("unexpected read")
        ) as read:
            with self.assertRaisesRegex(ValueError, "saved case task"):
                load_source_case(changed, 0, expected=self.case.snapshot)
        read.assert_not_called()

    def test_runner_prediction_conditions_every_step_in_physical_units(self):
        """This test aims to verify that runner prediction passes unchanged static masks.

        Test ID: WB05
        Given: Two pressure channels, history two, mask and dynamic scales [2,4].
        When: Predict three frames with a model adding the mask each normalized step.
        Expect: Physical channels increase by mask times [2,4] at every step.
        Why: Inspection plots must use the same conditioning and denormalization as training.
        """
        trajectory = self.case.test[0]
        actual = predict_trajectory(
            LatestPressurePlusMask(),
            torch.device("cpu"),
            torch.from_numpy(trajectory.values),
            2,
            normalization_scale=torch.tensor([2.0, 4.0]),
            static_fields=torch.from_numpy(trajectory.static_values),
        )
        np.testing.assert_array_equal(actual, expected_pressure(trajectory))

    def test_evaluation_prediction_conditions_every_step_in_physical_units(self):
        """This test aims to verify that evaluation prediction passes unchanged static masks.

        Test ID: WB06
        Given: A real adapted HDF5 trajectory and dynamic scales [2,4].
        When: Evaluate a model adding its mask to both latest normalized pressure channels.
        Expect: Predictions follow the analytic physical recurrence and references stay unchanged.
        Why: Saved-run evaluation must preserve conditioning outside the Lightning worker.
        """
        trajectory = self.case.test[0]
        actual, reference = evaluation._predict(
            LatestPressurePlusMask(),
            torch.tensor([2.0, 4.0]),
            trajectory,
            "cpu",
        )
        np.testing.assert_array_equal(actual, expected_pressure(trajectory))
        np.testing.assert_array_equal(reference, trajectory.values[2:])

    def test_model_comparison_conditions_and_denormalizes_before_metrics(self):
        """This test aims to verify that comparison metrics use conditioned physical predictions.

        Test ID: WB07
        Given: One real test trajectory and a deterministic pressure-plus-mask predictor.
        When: Evaluate comparison statistics using dynamic scales [2,4].
        Expect: Per-step L2 errors and final mean square equal independent NumPy calculations.
        Why: Comparison aggregation must not omit static inputs or evaluate normalized units.
        """
        trajectory = self.case.test[0]
        prediction = expected_pressure(trajectory).astype(np.float64)
        reference = trajectory.values[2:].astype(np.float64)
        expected_errors = np.linalg.norm(
            (prediction - reference).reshape(3, -1), axis=1
        )
        expected_errors /= np.linalg.norm(reference.reshape(3, -1), axis=1)
        with (
            patch.object(model_comparison, "build_model"),
            patch.object(
                model_comparison,
                "restore_prediction_model",
                return_value=(LatestPressurePlusMask(), torch.tensor([2.0, 4.0])),
            ),
        ):
            actual = model_comparison._evaluate_model(
                {"model": {}, "training": {"normalization": "max_abs"}},
                self.root / "mock-run",
                self.root / "mock.ckpt",
                self.case,
                3,
                1,
                "cpu",
            )
        np.testing.assert_allclose(actual["errors"], expected_errors, rtol=1e-12)
        self.assertAlmostEqual(
            actual["mean_square"], float(np.mean(prediction[-1] ** 2))
        )

    def test_loaded_layout_rejects_surplus_fno_input_channels(self):
        """This test aims to verify that model construction enforces exact static channel count.

        Test ID: WB14
        Given: A configuration declaring six FNO inputs for history2*pressure2 plus one mask.
        When: Parse the declaration, then construct its model against the loaded native layout.
        Expect: Parsing succeeds but construction requires exactly five actual input channels.
        Why: A static field can have multiple components, so exact counts require inspected layout.
        """
        path = write_campaign(self.root, self.case)
        configuration = json.loads(path.read_text())
        parameters = configuration.pop("models")["fno"]
        parameters.update(in_channels=6, out_channels=2)
        configuration.pop("visualization")
        configuration["model"] = {"model": "fno", "parameters": parameters}
        path.write_text(json.dumps(configuration), encoding="utf-8")
        settings = load_experiment(path)
        self.assertEqual(settings["model"]["parameters"]["in_channels"], 6)
        with self.assertRaisesRegex(ValueError, "dynamic history plus static channels"):
            run_models._model(settings, self.case)

    def test_non_fno_config_records_static_inputs(self):
        """This test aims to verify that experiment configuration records shearlet conditioning.

        Test ID: WB15
        Given: SNO or LSNO configured for a 2-by-3 pressure grid and one static mask channel.
        When: Parse the experiment without reading data or constructing a model.
        Expect: The resolved declaration preserves one static channel and the rectangular grid.
        Why: Conditioning must remain distinct from the two predicted dynamic pressure channels.
        """
        for model in ("sno", "lsno"):
            with self.subTest(model=model):
                path = write_campaign(self.root, self.case)
                configuration = json.loads(path.read_text())
                configuration.pop("models")
                configuration.pop("visualization")
                configuration["model"] = {
                    "model": model,
                    "parameters": {
                        "history": 2,
                        "channels_per_frame": 2,
                        "grid_size": [2, 3],
                        "static_channels": 1,
                    },
                }
                path.write_text(json.dumps(configuration), encoding="utf-8")
                parameters = load_experiment(path)["model"]["parameters"]
                self.assertEqual(parameters["static_channels"], 1)
                self.assertEqual(parameters["grid_size"], [2, 3])


class WellBaselineCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="well-baseline-campaign-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        environment = patch.dict(
            os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        )
        environment.start()
        cls.addClassCleanup(environment.stop)
        cls.spec = baseline_spec(cls.root)
        cls.case = load_source_case(cls.spec, 0)
        cls.path = write_campaign(cls.root, cls.case)
        cls.before = raw_bytes(cls.root)
        cls.output = comparisons.run_comparison(cls.path, 0)
        cls.directory = cls.root / "artifacts" / "runs" / "well-baseline-fno-fold-0"

    def test_real_fno_fit_and_test_complete_with_masked_native_nans(self):
        """This test aims to verify that a real conditioned Well FNO campaign completes.

        Test ID: WB08
        Given: Official HDF5 roles with bool masks, masked NaNs and three forecast targets.
        When: Run one actual CPU FNO epoch and the separate test worker.
        Expect: A checkpoint, completed status and finite full-grid test error are saved.
        Why: Static/nonfinite integration must work beyond isolated adapters and mock models.
        """
        self.assertTrue((self.directory / "checkpoints" / "last.ckpt").is_file())
        result = json.loads((self.directory / "result.json").read_text())
        self.assertTrue(math.isfinite(result["test"]["test/relative_l2_full"]))
        self.assertEqual(
            json.loads((self.directory / "run.json").read_text())["status"], "completed"
        )

    def test_saved_architecture_identifies_conditioning_and_boundary_policy(self):
        """This test aims to verify that the campaign records its baseline model input contract.

        Test ID: WB09
        Given: History two, two pressure targets and one static mask channel.
        When: Read architecture.json from the completed FNO campaign.
        Expect: Five input channels, two outputs and model-default/full-grid boundary policy.
        Why: Geometry conditioning must be reproducible without suggesting physical enforcement.
        """
        architecture = json.loads((self.directory / "architecture.json").read_text())
        self.assertEqual(architecture["parameters"]["in_channels"], 5)
        self.assertEqual(architecture["parameters"]["out_channels"], 2)
        self.assertEqual(architecture["boundary_handling"]["policy"], "model_default")
        self.assertEqual(architecture["boundary_handling"]["loss_domain"], "full_grid")
        self.assertFalse(
            architecture["boundary_handling"]["physical_boundary_enforcement"]
        )

    def test_saved_source_snapshot_and_scales_preserve_conditioning_policy(self):
        """This test aims to verify that the campaign saves exact source handling and training scales.

        Test ID: WB10
        Given: Explicit mask selection, nan_to_num policy and training pressure extrema [38,76].
        When: Read data.json and normalization.json from the actual run.
        Expect: Both policies and mask layout are recorded while scale contains only [38,76].
        Why: Workers and resume must replay the same source interpretation and train-only statistics.
        """
        snapshot = json.loads((self.directory / "data.json").read_text())
        statistics = json.loads((self.directory / "normalization.json").read_text())
        self.assertEqual(snapshot["source"]["nonfinite_policy"], "nan_to_num")
        self.assertEqual(snapshot["task"]["static_fields"], ["mask"])
        self.assertEqual(
            snapshot["layout"]["static_channels"],
            [
                {"field_name": "mask", "component": None, "unit": None},
            ],
        )
        self.assertEqual(statistics["scale"], [38.0, 76.0])
        self.assertEqual(statistics["training"], snapshot["membership"]["train"])

    def test_campaign_plots_dynamic_fields_for_official_role_records(self):
        """This test aims to verify that conditioned campaign plotting preserves official records.

        Test ID: WB11
        Given: A completed pressure-and-mask campaign with one inspected trajectory per role.
        When: Inspect train/validation images and the test comparison artifacts.
        Expect: Each role uses its first official identity and both pressure channel images exist.
        Why: Static geometry conditions forecasts without becoming an additional prediction image.
        """
        inspection = json.loads(
            (self.directory / "plots" / "predictions" / "inspection.json").read_text()
        )
        comparison = json.loads(
            (self.output / "fold-0" / "comparison.json").read_text()
        )
        for role in ("train", "val", "test"):
            with self.subTest(role=role):
                identity = (
                    comparison["test_record"]
                    if role == "test"
                    else inspection["records"][role][0]
                )
                self.assertEqual(
                    identity["record_id"],
                    getattr(self.case.membership, role)[0].record_id,
                )
                for channel in (0, 1):
                    if role == "test":
                        image = self.output / "fold-0" / f"channel-{channel:03d}.png"
                    else:
                        image = (
                            self.directory
                            / "plots"
                            / "predictions"
                            / role
                            / f"trajectory-000-channel-{channel:03d}.png"
                        )
                    self.assertTrue(image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertFalse((self.output / "fold-0" / "channel-002.png").exists())

    def test_completed_campaign_resume_never_refits(self):
        """This test aims to verify that conditioned campaign resume reuses saved scales and model.

        Test ID: WB12
        Given: A completed real FNO campaign with saved mask and nonfinite policies.
        When: Resume while worker launches and scale fitting deliberately fail if invoked.
        Expect: Resume succeeds and saved data, normalization and architecture bytes stay identical.
        Why: Replotting or continuing a completed experiment must not refit train statistics.
        """
        names = ("data.json", "normalization.json", "architecture.json")
        before = {name: (self.directory / name).read_bytes() for name in names}
        with (
            patch.object(
                runtime, "_launch", side_effect=AssertionError("unexpected worker")
            ) as launch,
            patch.object(
                run_data,
                "_fit_normalization",
                side_effect=AssertionError("unexpected refit"),
            ) as fit,
        ):
            output = comparisons.run_comparison(self.path, 0, resume=True)
        self.assertEqual(output, self.output)
        launch.assert_not_called()
        fit.assert_not_called()
        self.assertEqual(
            {name: (self.directory / name).read_bytes() for name in names}, before
        )

    def test_campaign_keeps_native_nan_and_mask_bytes_unchanged(self):
        """This test aims to verify that baseline source conversion never rewrites raw HDF5.

        Test ID: WB13
        Given: Exact source file bytes captured before conditioned training and plotting.
        When: Compare the collection after the complete campaign.
        Expect: Every native file remains byte-identical, including its NaNs and boolean mask.
        Why: Runtime sanitization must be an explicit interpretation, not a destructive data edit.
        """
        self.assertEqual(raw_bytes(self.root), self.before)


if __name__ == "__main__":
    unittest.main()
