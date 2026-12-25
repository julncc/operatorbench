"""Build operator models from explicit declarations or JSON files."""

from operatorbench.models import FNO2d, LSNO, SNO
from operatorbench.utils import read_json

MODEL_TYPES = {"fno": FNO2d, "sno": SNO, "lsno": LSNO}


def build_model(config):
    """Check a model declaration and construct the selected operator.

    The object must contain exactly ``model`` and ``parameters``. Model
    names are ``fno``, ``sno`` and ``lsno``; parameters are passed directly to
    the selected constructor, which checks their values.
    """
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
    if config["model"] not in MODEL_TYPES:
        raise ValueError("model must be fno, sno or lsno")
    if not isinstance(config["parameters"], dict):
        raise TypeError("parameters must be an object")
    return MODEL_TYPES[config["model"]](**config["parameters"])


def load_model(path):
    """Read a finite JSON model declaration and construct its operator."""
    return build_model(read_json(path))
