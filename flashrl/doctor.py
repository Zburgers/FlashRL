"""Runtime diagnostics for reproducible FlashRL experiments."""

from __future__ import annotations

import os
import platform
import tempfile
from pathlib import Path
from typing import Any

import gymnasium
import torch

from flashrl import __version__
from flashrl.envs.chrome import ChromeDino


def _directory_status(path: Path) -> dict[str, Any]:
    path.mkdir(parents=True, exist_ok=True)
    writable = False
    try:
        fd, temporary = tempfile.mkstemp(prefix=".flashrl-doctor-", dir=path)
        os.close(fd)
        Path(temporary).unlink()
        writable = True
    except OSError:
        pass
    return {"path": str(path.resolve()), "writable": writable}


def _chrome_version() -> str:
    """Open the real game once: the only check that proves training can work here."""

    try:
        with ChromeDino() as chrome:
            return chrome.browser_version
    except Exception as error:
        return f"unavailable: {str(error).splitlines()[0]}"


def collect_diagnostics(artifact_dir: str | Path = "runs") -> dict[str, Any]:
    return {
        "flashrl_version": __version__,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "gymnasium_version": gymnasium.__version__,
        "compute_device": "cuda" if torch.cuda.is_available() else "cpu",
        "artifact_directory": _directory_status(Path(artifact_dir)),
        "chrome_version": _chrome_version(),
    }
