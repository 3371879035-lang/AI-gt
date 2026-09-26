import importlib.util
from pathlib import Path
from types import SimpleNamespace

spec=importlib.util.spec_from_file_location('delivery_supervisor_test',Path(__file__).with_name('supervise_exports.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_capacity_keeps_memory_reserve_and_scales_with_real_memory(monkeypatch):
    monkeypatch.setattr(m.psutil,'cpu_count',lambda:22)
    monkeypatch.setattr(m.psutil,'virtual_memory',lambda:SimpleNamespace(available=10*2**30))
    assert m.capacity({},[])[0]==6
    assert m.capacity({},[2*2**30])[0]==2
    monkeypatch.setattr(m.psutil,'virtual_memory',lambda:SimpleNamespace(available=2*2**30))
    assert m.capacity({'owned':{}},[])[0]==1  # Never start another worker below reserve.


def test_reused_pid_is_not_owned(monkeypatch):
    proc=SimpleNamespace(create_time=lambda:100.,is_running=lambda:True)
    monkeypatch.setattr(m.psutil,'Process',lambda pid:proc)
    assert m.process_matches({'pid':1,'process_created':99.}) is None
    assert m.process_matches({'pid':1,'process_created':100.}) is proc


def test_exited_pid_is_not_owned(monkeypatch):
    def gone(pid): raise m.psutil.NoSuchProcess(pid)
    monkeypatch.setattr(m.psutil,'Process',gone)
    assert m.process_matches({'pid':1,'process_created':100.}) is None
