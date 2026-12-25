"""Small shared helpers for file I/O and tensor contracts."""

import hashlib
import json
from pathlib import Path


def _unique_keys(pairs):
    """Reject repeated JSON keys rather than silently selecting one value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"nonfinite JSON number: {value}")


def read_json(path):
    """Read finite JSON while rejecting duplicate keys and overflowed numbers."""
    with Path(path).open(encoding="utf-8") as file:
        value = json.load(
            file, object_pairs_hook=_unique_keys, parse_constant=_invalid_constant
        )
    try:
        json.dumps(value, allow_nan=False)
    except ValueError as error:
        raise ValueError("configuration contains a nonfinite JSON number") from error
    return value


def file_sha256(path):
    """Hash a file in bounded blocks without loading its contents into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def grid_shape(size, name):
    """Return an explicit two-axis grid from an integer or height/width pair.

    Every axis must be a Python integer of at least two. A returned tuple never
    aliases a caller-owned list, so later configuration edits cannot change it.
    """
    if isinstance(size, int) and not isinstance(size, bool):
        shape = (size, size)
    elif isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError(f"{name} must contain exactly two dimensions")
        shape = tuple(size)
    else:
        raise TypeError(f"{name} must be an integer or a height/width pair")
    for axis in shape:
        if not isinstance(axis, int) or isinstance(axis, bool):
            raise TypeError(f"{name} dimensions must be integers")
        if axis < 2:
            raise ValueError(f"{name} dimensions must be at least 2")
    return shape


def validate_float_tensor(value, name, dimensions, *, finite=True):
    """Require a nonempty float32/float64 tensor with the declared axis count.

    Model execution can postpone the finite check to report forecast positions.
    The local import keeps configuration-only imports independent of PyTorch.
    """
    import torch

    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must have float32 or float64 dtype")
    if value.ndim != dimensions or any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must have {dimensions} nonempty axes")
    if finite and not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values")
