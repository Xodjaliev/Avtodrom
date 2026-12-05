"""
Compute-device resolution shared by the detector and the OCR engine.

Keeps torch out of `config` import (torch is heavy) by resolving lazily and
caching the result. "auto" prefers CUDA, then Apple MPS, then CPU.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_resolved: str | None = None


def resolve_device(pref: str = "auto") -> str:
    """
    Return a device string usable by ultralytics / torch: "cuda:0", "mps" or "cpu".

    Cached after the first call. `pref` may be "auto", "cuda", "cpu", "mps" or a
    raw GPU index like "0".
    """
    global _resolved
    if _resolved is not None:
        return _resolved

    pref = (pref or "auto").lower()
    try:
        import torch
    except Exception:
        _resolved = "cpu"
        return _resolved

    def has_cuda() -> bool:
        try:
            return torch.cuda.is_available()
        except Exception:
            return False

    def has_mps() -> bool:
        try:
            return torch.backends.mps.is_available()
        except Exception:
            return False

    if pref in ("cuda", "gpu") or pref.isdigit():
        idx = pref if pref.isdigit() else "0"
        _resolved = f"cuda:{idx}" if has_cuda() else "cpu"
    elif pref == "mps":
        _resolved = "mps" if has_mps() else "cpu"
    elif pref == "cpu":
        _resolved = "cpu"
    else:  # auto
        if has_cuda():
            _resolved = "cuda:0"
        elif has_mps():
            _resolved = "mps"
        else:
            _resolved = "cpu"

    logger.info("Resolved compute device: %s (pref=%s)", _resolved, pref)
    return _resolved


def is_cuda(pref: str = "auto") -> bool:
    """True if the resolved device is a CUDA GPU (EasyOCR only accelerates CUDA)."""
    return resolve_device(pref).startswith("cuda")
