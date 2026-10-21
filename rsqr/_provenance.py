"""Provenance stamping.

Every artifact this pipeline writes carries a record of the code and environment that
produced it. The point is narrow but load-bearing: months from now, when a number in the
paper is questioned, the answer to "which code produced this?" has to be in the file
itself, not reconstructed from job logs and memory.

    from rsqr._provenance import provenance
    json.dump({**results, "provenance": provenance(config=cfg_dict)}, fh)

Nothing here raises. A missing git binary, a detached HEAD or an absent optional library
degrades to a recorded ``None`` rather than killing a 29-hour training run at the moment
it tries to save.
"""

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

_REPO = Path(__file__).resolve().parent.parent


def _git(*args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(_REPO), *args],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _version(module: str) -> Optional[str]:
    try:
        return __import__(module).__version__
    except Exception:
        return None


def config_hash(config: Any) -> str:
    """Stable SHA-256 over a config object.

    ``sort_keys`` makes the digest independent of dict ordering, so the same experiment
    described in a different key order hashes the same. ``default=str`` keeps Paths and
    tuples from raising.
    """
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def provenance(config: Any = None, seeds: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Snapshot of code + environment + inputs for embedding in an output artifact."""
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass

    # A dirty tree means the committed sha does not fully describe what ran, so the flag
    # matters as much as the sha itself.
    status = _git("status", "--porcelain")

    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "config_hash": None if config is None else config_hash(config),
        "config": config,
        "seeds": seeds,
        "host": socket.gethostname(),
        "gpu": gpu,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": platform.python_version(),
        "argv": sys.argv,
        "versions": {m: _version(m) for m in
                     ("torch", "numpy", "sklearn", "scipy", "pandas")},
    }
