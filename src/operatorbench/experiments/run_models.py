"""Build data-compatible stage models and restore run-owned checkpoints."""

import json
from pathlib import Path
import torch
from operatorbench.utils import grid_shape
from operatorbench.training.transport_pretraining import TransportPretraining
from operatorbench.models.model_config import build_model
from operatorbench.training.rollout_training import RolloutTraining
from operatorbench.experiments.run_data import _normalization_scale
from operatorbench.experiments.runtime import _progress


def _local_checkpoint(directory, name, *, required, pretraining=False):
    """Select a checkpoint only from this stage's own checkpoints directory."""
    directory = Path(directory)
    stage = directory / "pretraining" if pretraining else directory
    expected = directory.resolve()
    if pretraining:
        expected = expected / "pretraining"
    expected = expected / "checkpoints"
    path = stage / "checkpoints" / name
    if not path.exists() and not path.is_symlink():
        if required:
            raise FileNotFoundError(f"missing checkpoint: {path}")
        return None
    if not path.is_file():
        raise ValueError(f"checkpoint is not a file: {path}")
    if path.resolve().parent != expected:
        raise ValueError(f"checkpoint must stay in its own stage directory: {path}")
    return path


def _check_checkpoint_normalization(checkpoint, scale):
    """Reject checkpoint weights fitted with different saved scales."""
    if scale is None:
        return
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    saved = state.get("normalization_scale")
    if not isinstance(saved, torch.Tensor) or not torch.equal(saved.cpu(), scale.cpu()):
        raise ValueError(
            f"checkpoint normalization does not match this run: {checkpoint}"
        )


def _model(settings, case):
    """Build the configured model and check it fits the selected data."""
    spec = settings["model"]
    params = spec["parameters"]
    channels = case.layout.shape[-1]
    height, width = case.layout.shape[1:3]
    if spec["model"] == "fno":
        if params["out_channels"] != channels:
            raise ValueError("FNO output channels must match the data channels")
        inputs = case.history * channels + len(case.layout.static_channels)
        if params["in_channels"] != inputs:
            raise ValueError(
                "FNO input channels must match dynamic history plus static channels"
            )
        if height % 2:
            raise ValueError("FNO requires an even data height")
    else:
        if params["static_channels"] != len(case.layout.static_channels):
            raise ValueError(
                "model static_channels must match the data static channels"
            )
        if params["channels_per_frame"] != channels:
            raise ValueError("model channels_per_frame must match the data channels")
        if (height, width) != grid_shape(params["grid_size"], "model grid_size"):
            raise ValueError("model grid_size must match the data grid")
    return build_model(spec)


def _architecture(settings, model):
    """Describe the actual constructed model and its resolved settings."""
    return {
        "model": settings["model"]["model"],
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "parameters": settings["model"]["parameters"],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "modules": str(model),
        "boundary_handling": {
            "policy": "model_default",
            "spectral_extension": "periodic",
            "physical_boundary_enforcement": False,
            "loss_domain": "full_grid",
        },
    }


def _pretraining_module(settings, model, normalization_scale=None):
    options = {}
    if normalization_scale is not None:
        options["normalization_scale"] = normalization_scale
    return TransportPretraining(
        model,
        loss=settings["training"]["loss"],
        learning_rate=settings["pretraining"]["learning_rate"],
        **options,
    )


def _joint_model(settings, model, directory, normalization_scale=None):
    if not settings["pretraining"]["enabled"]:
        return model
    module = _pretraining_module(settings, model, normalization_scale)
    path = _local_checkpoint(directory, "last.ckpt", required=True, pretraining=True)
    _check_checkpoint_normalization(path, normalization_scale)
    _progress(settings, f"Loading transport pretraining checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    module.load_state_dict(checkpoint["state_dict"])
    return module.joint_model()


def _joint_module(settings, model, normalization_scale=None):
    train = settings["training"]
    options = {}
    if normalization_scale is not None:
        options["normalization_scale"] = normalization_scale
    return RolloutTraining(
        model,
        loss=train["loss"],
        learning_rate=train["learning_rate"],
        weight_decay=train["weight_decay"],
        scheduler_step=train["scheduler_step"],
        scheduler_gamma=train["scheduler_gamma"],
        checkpoint_steps=train["checkpoint_steps"],
        **options,
    )


def _checkpoint(settings, directory):
    checkpoint_dir = directory / "checkpoints"
    if settings["run"]["test_checkpoint"] == "last":
        return _local_checkpoint(directory, "last.ckpt", required=True)
    best = list(checkpoint_dir.glob("best-epoch=*.ckpt"))
    if len(best) != 1:
        raise ValueError(f"expected one best checkpoint, found {len(best)}")
    return _local_checkpoint(directory, best[0].name, required=True)


def _prediction_model(settings, case, directory, *, device=None, checkpoint_path=None):
    """Restore the validation-selected checkpoint for evaluation."""
    if checkpoint_path is None:
        checkpoint_path = _checkpoint(settings, directory)
    else:
        expected = Path(directory) / "checkpoints" / Path(checkpoint_path).name
        if Path(checkpoint_path).absolute() != expected.absolute():
            raise ValueError(
                f"checkpoint must belong to the selected run: {checkpoint_path}"
            )
        checkpoint_path = _local_checkpoint(directory, expected.name, required=True)
    with (Path(directory) / "data.json").open(encoding="utf-8") as file:
        if json.load(file) != case.snapshot:
            raise ValueError(
                "prediction data does not match this run's saved membership"
            )
    model = _model(settings, case)
    scale = _normalization_scale(settings, directory, case)
    module = _joint_module(settings, model, scale)
    _progress(settings, f"Loading model checkpoint for plots: {checkpoint_path}")
    _check_checkpoint_normalization(checkpoint_path, scale)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    module.load_state_dict(checkpoint["state_dict"])
    if device is None:
        device = (
            "cuda"
            if settings["execution"]["accelerator"] != "cpu"
            and torch.cuda.is_available()
            else "cpu"
        )
    device = torch.device(device)
    return module.model.to(device).eval(), device
