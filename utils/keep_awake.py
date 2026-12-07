"""Keep Windows from going to sleep while a video is being processed.

A whole day of CCTV takes an hour or more to process; the laptop's idle
sleep timer would otherwise stop the job half way. SetThreadExecutionState
asks Windows to stay awake for as long as the calling thread holds the
request (the screen may still turn off). Closing the lid or choosing Sleep
still puts the machine to sleep. Elsewhere than Windows this does nothing.
"""
import contextlib
import logging
import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

log = logging.getLogger(__name__)


def _kernel32():
    if sys.platform != "win32":
        return None
    import ctypes
    return ctypes.windll.kernel32


@contextlib.contextmanager
def keep_awake(enabled: bool = True):
    """Hold the "system required" state for the duration of the block."""
    k = _kernel32() if enabled else None
    held = False
    if k is not None:
        try:
            held = bool(k.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
        except Exception as e:  # never let this stop processing
            log.warning("could not keep the computer awake: %s", e)
    try:
        yield held
    finally:
        if held:
            try:
                k.SetThreadExecutionState(ES_CONTINUOUS)
            except Exception:
                pass
