"""Keep Windows from going to sleep while a video is being processed.

A whole day of CCTV takes an hour or more to process; the laptop's idle
sleep timer would otherwise stop the job half way. SetThreadExecutionState
asks Windows to stay awake for as long as the calling thread holds the
request (the screen may still turn off). Closing the lid or choosing Sleep
still puts the machine to sleep. Elsewhere than Windows this does nothing.

It also opts the process out of Windows' power throttling ("EcoQoS") for
the run: a window-less background process is otherwise often moved to the
slow efficiency cores / low clocks, which made a busy day 2-3x slower.
"""
import contextlib
import logging
import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
_PROCESS_POWER_THROTTLING = 4     # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling

log = logging.getLogger(__name__)


def _kernel32():
    if sys.platform != "win32":
        return None
    import ctypes
    return ctypes.windll.kernel32


def set_full_speed(on: bool, kernel=None) -> bool:
    """on=True: never throttle this process; on=False: let Windows decide again."""
    k = kernel if kernel is not None else _kernel32()
    if k is None:
        return False
    import ctypes

    class _State(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                    ("StateMask", ctypes.c_ulong)]

    st = _State(1, PROCESS_POWER_THROTTLING_EXECUTION_SPEED if on else 0, 0)
    try:
        me = ctypes.c_void_p(-1)          # GetCurrentProcess() pseudo-handle, 64-bit safe
        return bool(k.SetProcessInformation(me, _PROCESS_POWER_THROTTLING,
                                            ctypes.byref(st), ctypes.sizeof(st)))
    except Exception as e:
        log.warning("could not change power throttling: %s", e)
        return False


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
    fast = set_full_speed(True, k) if k is not None else False
    try:
        yield held
    finally:
        if fast:
            set_full_speed(False, k)
        if held:
            try:
                k.SetThreadExecutionState(ES_CONTINUOUS)
            except Exception:
                pass
