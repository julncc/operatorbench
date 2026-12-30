"""Forecast observed histories in training units and return physical fields."""

import torch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from operatorbench.training.rollout import rollout
from operatorbench.data.normalization import copy_scale, denormalize, normalize


def restore_prediction_model(model, checkpoint_path, device, *, normalization):
    """Restore model weights and physical channel scales from a checkpoint.

    The supplied model determines the evaluation grid. Only its ``model.``
    state is restored; optimizer and training-module state are not needed for
    prediction. Normalized runs must retain their positive finite scales.
    Training resume and saved-run provenance checks belong to the caller.
    """
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)[
        "state_dict"
    ]
    scale = state.get("normalization_scale")
    # Keep module version metadata when unpacking a Lightning checkpoint.
    for name in list(state):
        if not name.startswith("model."):
            del state[name]
    consume_prefix_in_state_dict_if_present(state, "model.")
    model.load_state_dict(state)
    if normalization == "max_abs" and scale is None:
        raise ValueError(f"normalized model checkpoint has no scale: {checkpoint_path}")
    if scale is not None:
        scale = copy_scale(scale).to(device)
    return model.to(device).eval(), scale


def predict_trajectory(
    model, device, trajectory, history, *, normalization_scale=None, static_fields=None
):
    """Return the forecast after an unbatched (time, x, y, channel) history.

    Only the first ``history`` frames reach the model. The remaining frames
    determine the forecast length, without supplying their values. Optional
    (x, y, channel) static fields condition every step in their original units.
    The returned NumPy array contains physical-unit predictions on the CPU.
    """
    context = trajectory[:history].unsqueeze(0).to(device)
    static = None if static_fields is None else static_fields.unsqueeze(0).to(device)
    scale = None if normalization_scale is None else normalization_scale.to(device)
    with torch.inference_mode():
        if scale is not None:
            context = normalize(context, scale)
        predictions = rollout(
            model,
            context,
            len(trajectory) - history,
            static_fields=static,
        ).predictions
        if scale is not None:
            predictions = denormalize(predictions, scale)
    return predictions[0].cpu().numpy()
