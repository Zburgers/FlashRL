"""Atomic, versioned checkpoints shared by every agent."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import torch

from flashrl.schemas import (
    ACTION_SCHEMA_VERSION,
    ENVIRONMENT_VERSION,
    OBSERVATION_SCHEMA_VERSION,
    REWARD_SCHEMA_VERSION,
)

CHECKPOINT_FORMAT_VERSION = 3
VERSIONS = {
    "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
    "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
    "action_schema_version": ACTION_SCHEMA_VERSION,
    "reward_schema_version": REWARD_SCHEMA_VERSION,
    "environment_version": ENVIRONMENT_VERSION,
}


class CheckpointCompatibilityError(ValueError):
    """Raised before an incompatible checkpoint can construct a policy."""


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Save without ever exposing a partially written file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(handle)
    try:
        torch.save(VERSIONS | payload, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    for field, expected in VERSIONS.items():
        actual = checkpoint.get(field)
        if actual != expected:
            name = field.replace("_schema_version", "").replace("_version", "")
            raise CheckpointCompatibilityError(
                f"Incompatible checkpoint {name}: expected {expected}, found {actual!r}"
            )
    return checkpoint
