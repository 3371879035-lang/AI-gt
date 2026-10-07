import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resource_scheduler as scheduler


def job(tmp_path, ident="one", code="print('ok')", **extra):
    return {"id": ident, "command": [sys.executable, "-u", "-c", code],
            "cwd": str(tmp_path), "threads": 1, "estimate_gib": 0.15, **extra}


def resources(**extra):
    return {"logical_cpus": 22, "cpu_percent": 0.0, "available_gib": 16.0,
            "own_cpu_percent": 0.0, **extra}


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(scheduler, "_system_sample", lambda: resources())
    return dict(sample_interval=0.025, ramp_interval=0.025, warmup_seconds=0.05,
                reserve_gib=1.0, max_idle_seconds=0.1)


def test_pending_memory_is_reserved_before_rss_appears():
    active = [{"reserved_gib": 3.0, "rss_gib": 0.1, "threads": 1}] * 2
    result = scheduler.admission_decision({"estimate_gib": 1.1, "threads": 1}, active,
                                          resources(available_gib=8.5))
    assert not result["allowed"]
    assert result["unrealized_memory_reservations_gib"] == pytest.approx(5.8)
    assert "memory_headroom_after_pending_reservations" in result["reasons"]


def test_resource_policy_allows_more_than_four_workers():
    active = [{"reserved_gib": 1.1, "rss_gib": 1.0, "threads": 1}] * 7
    result = scheduler.admission_decision({"estimate_gib": 1.1, "threads": 1}, active,
                                          resources(cpu_percent=30, own_cpu_percent=30))
    assert result["allowed"]


def test_other_user_cpu_is_not_assumed_available():
    result = scheduler.admission_decision({"estimate_gib": 1.1, "threads": 6}, [],
                                          resources(cpu_percent=65, own_cpu_percent=0))
    assert not result["allowed"]
    assert result["external_cpu_percent"] == 65


def test_current_cpu_saturation_prevents_expansion():
    result = scheduler.admission_decision({"estimate_gib": 0.1, "threads": 1}, [],
                                          resources(cpu_percent=90, own_cpu_percent=90))
    assert "current_system_cpu_above_launch_target" in result["reasons"]


def test_observed_peak_not_underestimated_by_next_recipe():
    result = scheduler.admission_decision({"estimate_gib": 0.2, "threads": 1, "resource_group": "attention"},
                                          [], resources(available_gib=5), {"attention": 3})
    assert result["reserved_gib"] == pytest.approx(3.9)
    assert not result["allowed"]


def test_duplicate_run_lock_is_rejected(tmp_path):
    with scheduler.RunLock(tmp_path):
        with pytest.raises(scheduler.RunLockedError):
            with scheduler.RunLock(tmp_path):
                pass
    with scheduler.RunLock(tmp_path):
        pass


def test_stale_pid_without_matching_creation_time_is_not_alive():
    own = scheduler.process_identity(os.getpid())
    assert scheduler.identity_alive(own)
    assert not scheduler.identity_alive({**own, "create_time": own["create_time"] - 100})


def test_existing_live_worker_refuses_relaunch_without_killing_it(tmp_path, quick):
    run = tmp_path / "run"
    scheduler.atomic_json(run / "STATE.json", {"active": [{"id": "prior", **scheduler.process_identity(os.getpid())}]})
    with pytest.raises(scheduler.RunLockedError, match="Previous run"):
        scheduler.execute_jobs([job(tmp_path)], run, **quick)
    assert psutil.pid_exists(os.getpid())


def test_completed_queue_has_logs_identities_and_no_active_workers(tmp_path, quick):
    result = scheduler.execute_jobs([job(tmp_path, code="import os; print(os.environ['OMP_NUM_THREADS'])", threads=2)],
                                    tmp_path / "run", **quick)
    assert result["status"] == "completed"
    finished = result["results"][0]
    assert finished["identity"]["create_time"] > 0
    assert not scheduler.identity_alive(finished["identity"])
    assert Path(finished["log"]).read_text().strip() == "2"
    assert finished["resources"]["peak_rss_gib_sampled"] >= 0
    assert result["state"]["active"] == []
    assert result["state"]["policy"]["max_workers"] is None
    assert scheduler.snapshot(tmp_path / "run")["status"] == "completed"


def test_short_queue_can_scale_beyond_four_processes(tmp_path, quick):
    jobs = [job(tmp_path, f"job{i}", "import time; time.sleep(.6)") for i in range(7)]
    result = scheduler.execute_jobs(jobs, tmp_path / "run", **quick)
    assert result["status"] == "completed"
    events = scheduler.read_json(tmp_path / "run/EVENTS.json")
    assert max(e.get("concurrent_workers", 0) for e in events) >= 5
    assert all(not scheduler.identity_alive(r["identity"]) for r in result["results"])


def test_completed_jobs_are_not_run_again(tmp_path, quick):
    code = "from pathlib import Path; p=Path('count.txt'); p.write_text(str(int(p.read_text())+1) if p.exists() else '1')"
    jobs = [job(tmp_path, code=code)]
    scheduler.execute_jobs(jobs, tmp_path / "run", **quick)
    scheduler.execute_jobs(jobs, tmp_path / "run", **quick)
    assert (tmp_path / "count.txt").read_text() == "1"


def test_run_contract_cannot_be_replaced(tmp_path, quick):
    scheduler.execute_jobs([job(tmp_path)], tmp_path / "run", **quick)
    with pytest.raises(ValueError, match="different job contract"):
        scheduler.execute_jobs([job(tmp_path, code="print('different')")], tmp_path / "run", **quick)


def test_expired_deadline_does_not_start_any_process(tmp_path, quick):
    result = scheduler.execute_jobs([job(tmp_path, code="raise RuntimeError('must not run')")],
                                    tmp_path / "run", deadline=time.time() - 1, **quick)
    assert result["results"][0]["status"] == "deferred_deadline"
    assert not (tmp_path / "run/jobs/one/worker.log").exists()


def test_deadline_does_not_kill_an_already_running_job(tmp_path, quick):
    quick["warmup_seconds"] = 10
    code = "import time; from pathlib import Path; time.sleep(.3); Path('finished.txt').write_text('ok')"
    result = scheduler.execute_jobs([job(tmp_path, "first", code), job(tmp_path, "later")],
                                    tmp_path / "run", deadline=time.time() + 0.15, **quick)
    assert [r["status"] for r in result["results"]] == ["completed", "deferred_deadline"]
    assert (tmp_path / "finished.txt").read_text() == "ok"


def test_unavailable_resources_defer_instead_of_waiting_forever(tmp_path, quick, monkeypatch):
    monkeypatch.setattr(scheduler, "_system_sample", lambda: resources(available_gib=0.1))
    result = scheduler.execute_jobs([job(tmp_path)], tmp_path / "run", **quick)
    assert result["results"][0]["status"] == "deferred_resource"


def test_timeout_cleans_only_its_own_process_tree(tmp_path, quick):
    child_code = "import time; time.sleep(30)"
    code = ("import subprocess,sys,time,json,psutil; from pathlib import Path; "
            f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}]); "
            "Path('child.json').write_text(json.dumps({'pid':p.pid,'create_time':psutil.Process(p.pid).create_time()})); time.sleep(30)")
    own = scheduler.process_identity(os.getpid())
    result = scheduler.execute_jobs([job(tmp_path, code=code, timeout_seconds=0.6)],
                                    tmp_path / "run", **quick)
    assert result["results"][0]["status"] == "timed_out"
    child = json.loads((tmp_path / "child.json").read_text())
    until = time.time() + 3
    while scheduler.identity_alive(child) and time.time() < until:
        time.sleep(0.02)
    assert not scheduler.identity_alive(child)
    assert scheduler.identity_alive(own)


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object lifecycle guarantee")
def test_worker_exit_cleans_unobserved_background_child(tmp_path, quick):
    child_code = "import time; time.sleep(30)"
    code = ("import subprocess,sys,json,psutil; from pathlib import Path; "
            f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}]); "
            "Path('child.json').write_text(json.dumps({'pid':p.pid,'create_time':psutil.Process(p.pid).create_time()}))")
    result = scheduler.execute_jobs([job(tmp_path, code=code)], tmp_path / "run", **quick)
    assert result["status"] == "completed"
    child = json.loads((tmp_path / "child.json").read_text())
    until = time.time() + 3
    while scheduler.identity_alive(child) and time.time() < until:
        time.sleep(0.02)
    assert not scheduler.identity_alive(child)


@pytest.mark.parametrize("ident", ["../outside", "CON", "a/b", "one.", ""])
def test_invalid_job_id_is_rejected(tmp_path, ident, quick):
    with pytest.raises(ValueError):
        scheduler.execute_jobs([job(tmp_path, ident)], tmp_path / "run", **quick)


def test_naive_deadline_rejected():
    with pytest.raises(ValueError):
        scheduler._deadline_timestamp("2026-09-27T15:00:00")
    assert scheduler._deadline_timestamp("2026-09-27T15:00:00+08:00") > 0


def test_snapshot_cli_is_short_json(tmp_path, quick):
    scheduler.execute_jobs([job(tmp_path)], tmp_path / "run", **quick)
    completed = subprocess.run([sys.executable, str(Path(scheduler.__file__)), "--snapshot", str(tmp_path / "run")],
                               text=True, capture_output=True, check=True)
    assert json.loads(completed.stdout)["counts"]["completed"] == 1
