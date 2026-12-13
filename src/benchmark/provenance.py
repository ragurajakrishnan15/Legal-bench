"""Append-only provenance logging and benchmark fingerprints."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterable
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from src import __version__
from src.io import iter_jsonl, write_jsonl
from src.models import EvalSample


@lru_cache(maxsize=1)
def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5, check=False)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def config_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


class ProvenanceLogger:
    """Writes one JSON line per pipeline event to ``<dir>/<stream>.jsonl``."""

    def __init__(self, provenance_dir: str | Path = "data/provenance", stream: str = "events"):
        self.path = Path(provenance_dir) / f"{stream}.jsonl"

    def log(self, event: str, run_id: str | None = None, **payload: Any) -> dict[str, Any]:
        record = {
            "event": event,
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "package_version": __version__,
            "git_commit": git_commit(),
            **payload,
        }
        write_jsonl(self.path, [record], append=True)
        return record

    def events(self, run_id: str | None = None, event: str | None = None
               ) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = list(iter_jsonl(self.path))
        if run_id:
            rows = [r for r in rows if r.get("run_id") == run_id]
        if event:
            rows = [r for r in rows if r.get("event") == event]
        return rows


def manifest(samples: Iterable[EvalSample]) -> dict[str, str]:
    """``sample_id -> content_hash`` map used to detect eval-set changes between runs."""
    return {s.sample_id: s.content_hash for s in samples}


def fingerprint(samples: Iterable[EvalSample]) -> str:
    """Order-independent hash of the eval set's contents."""
    hashes = sorted(s.content_hash for s in samples)
    return hashlib.sha256("".join(hashes).encode()).hexdigest()[:16]


def diff_manifests(old: dict[str, str], new: dict[str, str]) -> dict[str, list[str]]:
    """Answer "did the eval data change?" in one call."""
    return {
        "added": sorted(set(new) - set(old)),
        "removed": sorted(set(old) - set(new)),
        "changed": sorted(k for k in set(old) & set(new) if old[k] != new[k]),
    }
