"""The laptop must not idle-sleep in the middle of a long processing run."""
import pytest

from utils import keep_awake as ka


class _FakeKernel:
    def __init__(self, ok=1):
        self.calls, self.ok = [], ok

    def SetThreadExecutionState(self, flags):
        self.calls.append(flags)
        return self.ok


def test_holds_the_awake_state_for_the_block_and_releases_it(monkeypatch):
    k = _FakeKernel()
    monkeypatch.setattr(ka, "_kernel32", lambda: k)
    with ka.keep_awake() as held:
        assert held
        assert k.calls == [ka.ES_CONTINUOUS | ka.ES_SYSTEM_REQUIRED]
    assert k.calls[-1] == ka.ES_CONTINUOUS


def test_released_even_when_the_job_fails(monkeypatch):
    k = _FakeKernel()
    monkeypatch.setattr(ka, "_kernel32", lambda: k)
    with pytest.raises(RuntimeError):
        with ka.keep_awake():
            raise RuntimeError("boom")
    assert k.calls[-1] == ka.ES_CONTINUOUS


def test_disabled_or_not_windows_does_nothing(monkeypatch):
    k = _FakeKernel()
    monkeypatch.setattr(ka, "_kernel32", lambda: k)
    with ka.keep_awake(enabled=False) as held:
        assert not held
    assert k.calls == []
    monkeypatch.setattr(ka, "_kernel32", lambda: None)
    with ka.keep_awake() as held:
        assert not held


def test_processing_job_runs_inside_the_hold(monkeypatch):
    import web.tasks as tasks
    k = _FakeKernel()
    monkeypatch.setattr(ka, "_kernel32", lambda: k)
    seen = {}
    monkeypatch.setattr(tasks, "_run_processing_job",
                        lambda job_id: seen.setdefault("calls", list(k.calls)) and {"ok": job_id})
    assert tasks.run_processing_job("j1") == {"ok": "j1"}
    assert seen["calls"] == [ka.ES_CONTINUOUS | ka.ES_SYSTEM_REQUIRED]
    assert k.calls[-1] == ka.ES_CONTINUOUS


@pytest.mark.skipif(ka._kernel32() is None, reason="Windows only")
def test_real_windows_call_works():
    with ka.keep_awake() as held:
        assert held


class _FakeKernelQoS(_FakeKernel):
    def __init__(self):
        super().__init__()
        self.qos = []

    def SetProcessInformation(self, h, cls, ref, size):
        self.qos.append(ref._obj.ControlMask)
        return 1


def test_power_throttling_is_off_during_the_run_and_restored(monkeypatch):
    k = _FakeKernelQoS()
    monkeypatch.setattr(ka, "_kernel32", lambda: k)
    with ka.keep_awake():
        assert k.qos == [ka.PROCESS_POWER_THROTTLING_EXECUTION_SPEED]
    assert k.qos == [ka.PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0]


@pytest.mark.skipif(ka._kernel32() is None, reason="Windows only")
def test_real_power_throttling_call_works():
    assert ka.set_full_speed(True) and ka.set_full_speed(False)
