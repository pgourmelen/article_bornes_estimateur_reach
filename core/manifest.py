"""Deterministic SeedSequence management and reproducibility manifests."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
import scipy


def derive_seed_sequence(master_seed: int, task_key: str) -> np.random.SeedSequence:
    """Derive a collision-free SeedSequence from (master_seed, task_key).

    Using a cryptographic hash of task_key as spawn entropy guarantees that
    each logical task/batch receives the exact same SeedSequence regardless of
    execution order or the number of parallel workers.
    """
    digest = hashlib.sha256(f"{master_seed}:{task_key}".encode("utf-8")).digest()
    entropy = int.from_bytes(digest[:16], byteorder="little", signed=False)
    return np.random.SeedSequence(entropy)


def get_git_commit() -> str:
    """Return short git commit hash if inside a git repo, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def write_manifest(
    output_dir: Path,
    *,
    master_seed: int,
    profile: str,
    workers: int,
    experiments: list[str],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write reproducibility manifest.json in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "master_seed": master_seed,
        "profile": profile,
        "workers": workers,
        "experiments": experiments,
        "git_commit": get_git_commit(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    if extra:
        payload["extra"] = extra
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path
