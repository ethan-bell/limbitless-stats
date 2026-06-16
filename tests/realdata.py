"""
Locate the lab's real validation files for the (skippable) real-data
regression tests, without hard-coding any one author's machine.

Resolution order for a given filename:
  1. Each directory in the LIMBITLESS_DATA_DIR env var (os.pathsep-
     separated), searched recursively.
  2. A repo-local ``data/`` directory, searched recursively.
  3. A few historical locations this project has used, for convenience.

If the file is not found, the calling test SKIPS (it never fails just
because the private data is absent on this machine). To turn these
strong, exact-reproduction checks on, point LIMBITLESS_DATA_DIR at the
folder holding the legacy files, e.g.:

    export LIMBITLESS_DATA_DIR="/path/to/Limbitless"
    python -m pytest tests/ -q
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

_HISTORICAL = [
    "/mnt/user-data/uploads",
    "/mnt/project",
]


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    env = os.environ.get("LIMBITLESS_DATA_DIR", "")
    for part in env.split(os.pathsep):
        if part.strip():
            roots.append(Path(part.strip()))
    roots.append(_REPO_ROOT / "data")
    roots.extend(Path(h) for h in _HISTORICAL)
    return roots


def find_data_file(name: str) -> Path | None:
    """Return the path to ``name`` under any candidate root (searched
    recursively), or None if it cannot be found anywhere."""
    for root in _candidate_roots():
        try:
            if not root.exists():
                continue
            direct = root / name
            if direct.exists():
                return direct
            for hit in root.rglob(name):
                return hit
        except (OSError, PermissionError):
            continue
    return None
