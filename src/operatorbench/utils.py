"""Small shared helpers for explicit configuration and metadata I/O."""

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
