"""Record what produced a result: package versions, hardware and the code version.

Every results file stores this, so a number in the paper can be traced to the exact code
and environment that made it.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from typing import Dict


def _git(*args: str) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, timeout=10)
    return out.stdout.strip() if out.returncode == 0 else ""


def run_info() -> Dict[str, object]:
    """Versions, device and git commit. Never raises: missing pieces are recorded as None."""
    info: Dict[str, object] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("torch", "torchvision", "timm", "numpy", "sklearn", "scipy"):
        try:
            info[name] = __import__(name).__version__
        except Exception:
            info[name] = None
    try:
        import torch

        info["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        info["device"] = None
    try:
        info["commit"] = _git("rev-parse", "HEAD") or None
        info["uncommitted_changes"] = bool(_git("status", "--porcelain", "--untracked-files=no")) if info["commit"] else None
    except Exception:
        info["commit"], info["uncommitted_changes"] = None, None
    return info
