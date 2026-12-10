"""Build an operator model from a JSON configuration file."""

import json
from pathlib import Path

from .models import FNO2d, LSNO, SNO


def _unique_keys(pairs):
    """Reject repeated keys rather than silently choosing one value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def load_model(path):
    """Read a model name and constructor parameters, then build the model.

    The JSON object must contain exactly ``model`` and ``parameters``. Model
    names are ``fno``, ``sno`` and ``lsno``; parameters are passed directly to
    the selected constructor, which checks their values.
    """
    with Path(path).open(encoding="utf-8") as file:
        config = json.load(file, object_pairs_hook=_unique_keys)

    if not isinstance(config, dict):
        raise TypeError("model configuration must be an object")
    required = {"model", "parameters"}
    missing = required - config.keys()
    unknown = config.keys() - required
    if missing or unknown:
        raise ValueError(
            f"model configuration: missing keys {sorted(missing)}, "
            f"unknown keys {sorted(unknown)}"
        )
    if not isinstance(config["model"], str):
        raise TypeError("model must be a string")
    models = {"fno": FNO2d, "sno": SNO, "lsno": LSNO}
    if config["model"] not in models:
        raise ValueError("model must be fno, sno or lsno")
    if not isinstance(config["parameters"], dict):
        raise TypeError("parameters must be an object")
    return models[config["model"]](**config["parameters"])
