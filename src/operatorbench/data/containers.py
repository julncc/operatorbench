"""Eager trajectory tensors and their saved scientific identities.

Generated and external source loading lives in ``case_data``. These containers
hold already adapted tensors without parsing configuration or reading records.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class RoleData:
    """Trajectory tensor, optional static inputs and identities in the same order.

    Static inputs have shape (trajectory, x, y, channel) and are not forecast
    targets. None denotes a role without static conditioning.
    """

    trajectories: torch.Tensor
    record_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    static_fields: torch.Tensor | None = None


@dataclass(frozen=True)
class CaseData:
    """One saved fold and its train, validation and test trajectories."""

    name: str
    path: Path
    fold: int
    train: RoleData
    val: RoleData
    test: RoleData
    times: np.ndarray
    history: int
