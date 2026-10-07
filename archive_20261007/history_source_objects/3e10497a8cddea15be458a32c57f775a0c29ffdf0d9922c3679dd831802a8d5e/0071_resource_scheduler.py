"""Finite, resource-aware CPU job execution; no model/API/controller decisions.

Public entry point: execute_jobs([{id, command: [...], cwd, threads?,
estimate_gib?, timeout_seconds?, resource_group?}], run_dir, ...).
Windows workers are assigned while suspended to owned kill-on-close Job Objects.
This prevents orphan workers even if the scheduler itself is terminated.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime

import psutil

GIB = 1024 ** 3
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
TERMINAL = {"completed", "failed", "timed_out"}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.025 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def process_identity(pid):
    try:
        proc = psutil.Process(pid)
        return {"pid": proc.pid, "create_time": proc.create_time()}
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


def identity_alive(identity):
    if not identity:
        return False
    try:
        proc = psutil.Process(identity["pid"])
        return (abs(proc.create_time() - identity["create_time"]) < 1e-4
                and proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


class RunLockedError(RuntimeError):
    pass


class RunLock:
    """OS lock, not a PID-only claim. A stale lock file is harmless."""
    def __init__(self, run_dir):
        self.path = Path(run_dir) / "RUN.lock"
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            stream.write(b" ")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            stream.close()
            raise RunLockedError(f"Another scheduler owns {self.path.parent}") from exc
        self.stream = stream
        return self

    def __exit__(self, *_):
        if self.stream:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None


class _WindowsJob:
    """Owned kernel capability: closing it cannot terminate an unrelated PID."""
    def __init__(self):
        from ctypes import wintypes as w
        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                        ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", w.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD),
                        ("SchedulingClass", w.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in
                        ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                         "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", IO),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]
        self.extended_type = Extended
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([ctypes.c_void_p, w.LPCWSTR], w.HANDLE),
            "SetInformationJobObject": ([w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD], w.BOOL),
            "AssignProcessToJobObject": ([w.HANDLE, w.HANDLE], w.BOOL),
            "QueryInformationJobObject": ([w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD,
                                           ctypes.c_void_p], w.BOOL),
            "CloseHandle": ([w.HANDLE], w.BOOL),
        }
        for name, (args, result) in signatures.items():
            getattr(self.api, name).argtypes = args
            getattr(self.api, name).restype = result
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def assign_and_resume(self, process):
        from ctypes import wintypes as w
        if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        ntdll = ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.argtypes = [w.HANDLE]
        ntdll.NtResumeProcess.restype = ctypes.c_long
        status = ntdll.NtResumeProcess(int(process._handle))
        if status != 0:
            raise OSError(f"NtResumeProcess failed with NTSTATUS {status:#x}")

    def peak_commit_gib(self):
        info = self.extended_type()
        if self.handle and self.api.QueryInformationJobObject(
                self.handle, 9, ctypes.byref(info), ctypes.sizeof(info), None):
            return info.PeakJobMemoryUsed / GIB
        return 0.0

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def _deadline_timestamp(value):
    if value is None:
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.timestamp()
    raise ValueError("deadline must be a Unix timestamp or timezone-aware datetime/ISO string")


def _normalize_jobs(jobs, default_estimate_gib, default_timeout):
    normalized = []
    seen = set()
    devices = {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)],
               *[f"LPT{i}" for i in range(1, 10)]}
    for original in jobs:
        job = dict(original)
        ident = job.get("id", "")
        if (not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", ident)
                or ident.endswith(".") or ident.split(".")[0].upper() in devices or ident in seen):
            raise ValueError(f"Invalid or duplicate job id: {ident!r}")
        seen.add(ident)
        command = job.get("command")
        if not isinstance(command, list) or not command or any(not isinstance(x, str) or "\0" in x for x in command):
            raise ValueError("command must be a nonempty list of strings, never shell text")
        cwd = Path(job["cwd"]).resolve(strict=True)
        if not cwd.is_dir():
            raise ValueError(f"Not a directory: {cwd}")
        job.update(cwd=str(cwd), threads=job.get("threads", 1),
                   estimate_gib=float(job.get("estimate_gib", default_estimate_gib)),
                   timeout_seconds=float(job.get("timeout_seconds", default_timeout)),
                   resource_group=str(job.get("resource_group", "default")))
        if (type(job["threads"]) is not int or job["threads"] < 1
                or not math.isfinite(job["estimate_gib"]) or job["estimate_gib"] <= 0
                or not math.isfinite(job["timeout_seconds"]) or job["timeout_seconds"] <= 0):
            raise ValueError("threads, estimate_gib and timeout_seconds must be positive")
        normalized.append(job)
    return normalized


def admission_decision(job, active, resources, history_peaks=None, *, reserve_gib=2.5,
                       reserve_threads=2, target_cpu_percent=85, peak_margin=1.3):
    """Pure admission policy. No active worker is killed to make room for another."""
    history_peaks = history_peaks or {}
    estimate = max(job["estimate_gib"], history_peaks.get(job.get("resource_group", "default"), 0) * peak_margin)
    outstanding = sum(max(0.0, a["reserved_gib"] - a.get("rss_gib", 0.0)) for a in active)
    memory_headroom = resources["available_gib"] - reserve_gib - outstanding
    logical = resources["logical_cpus"]
    external_cpu = max(0.0, resources["cpu_percent"] - resources.get("own_cpu_percent", 0.0))
    external_cores = external_cpu * logical / 100
    usable_cores = max(0.0, min(logical - reserve_threads, logical * target_cpu_percent / 100) - external_cores)
    committed_threads = sum(a["threads"] for a in active)
    reasons = []
    if memory_headroom < estimate:
        reasons.append("memory_headroom_after_pending_reservations")
    if committed_threads + job["threads"] > usable_cores + 1e-9:
        reasons.append("cpu_headroom_after_external_load_and_thread_reserve")
    if resources["cpu_percent"] >= target_cpu_percent:
        reasons.append("current_system_cpu_above_launch_target")
    return {"allowed": not reasons, "reasons": reasons, "reserved_gib": estimate,
            "unrealized_memory_reservations_gib": outstanding,
            "memory_headroom_gib": memory_headroom, "usable_cores": usable_cores,
            "committed_threads": committed_threads, "external_cpu_percent": external_cpu}


def _system_sample():
    return {"cpu_percent": psutil.cpu_percent(interval=None),
            "available_gib": psutil.virtual_memory().available / GIB,
            "logical_cpus": psutil.cpu_count(logical=True) or 1}


def _owned_processes(active):
    identities = active["descendants"]
    root = active["identity"]
    if identity_alive(root):
        try:
            for proc in psutil.Process(root["pid"]).children(recursive=True):
                identities[proc.pid] = {"pid": proc.pid, "create_time": proc.create_time()}
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return [identity for identity in [root, *identities.values()] if identity_alive(identity)]


def _sample_worker(active, now):
    rss = 0.0
    cpu_delta = 0.0
    for identity in _owned_processes(active):
        try:
            proc = psutil.Process(identity["pid"])
            if abs(proc.create_time() - identity["create_time"]) >= 1e-4:
                continue
            memory = proc.memory_info()
            rss += memory.rss / GIB
            active["peak_reported_rss_gib"] = max(active["peak_reported_rss_gib"],
                                                  getattr(memory, "peak_wset", memory.rss) / GIB)
            times = proc.cpu_times()
            value = times.user + times.system
            key = (identity["pid"], identity["create_time"])
            previous = active["last_cpu"].get(key, 0.0)
            cpu_delta += max(0, value - previous)
            active["last_cpu"][key] = value
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    elapsed = max(now - active["sampled_at"], 1e-9)
    active["sampled_at"] = now
    active["cpu_percent_one_core"] = cpu_delta * 100 / elapsed
    active["cpu_seconds_sampled"] += cpu_delta
    active["rss_gib"] = rss
    active["peak_rss_gib_sampled"] = max(active["peak_rss_gib_sampled"], rss)
    if active["job_object"]:
        active["peak_commit_gib"] = max(active["peak_commit_gib"], active["job_object"].peak_commit_gib())


def _launch(job, directory, reservation):
    directory.mkdir(parents=True, exist_ok=True)
    log = (directory / "worker.log").open("ab", buffering=0)
    env = os.environ.copy()
    env.update({name: str(job["threads"]) for name in THREAD_ENV})
    env["PYTHONUTF8"] = "1"
    process = None
    owned_job = None
    try:
        if os.name == "nt":
            owned_job = _WindowsJob()
            flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS | 0x4  # CREATE_SUSPENDED
            process = subprocess.Popen(job["command"], cwd=job["cwd"], env=env,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=flags, close_fds=True)
        else:
            process = subprocess.Popen(job["command"], cwd=job["cwd"], env=env,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True)
        identity = process_identity(process.pid)
        if identity is None:
            raise RuntimeError("Worker exited before its process identity could be recorded")
        if owned_job:
            owned_job.assign_and_resume(process)
        now = time.time()
        return dict(job=job, process=process, identity=identity, job_object=owned_job, log=log,
                    descendants={}, started_at=now, sampled_at=now, rss_gib=0.0,
                    reserved_gib=reservation, threads=job["threads"], last_cpu={},
                    cpu_percent_one_core=0.0, cpu_seconds_sampled=0.0,
                    peak_rss_gib_sampled=0.0, peak_reported_rss_gib=0.0, peak_commit_gib=0.0)
    except BaseException:
        if owned_job:
            owned_job.close()
        if process and process.poll() is None:
            process.kill()  # Newly created handle, before its identity can escape this scope.
            process.wait(timeout=5)
        log.close()
        raise


def _cleanup_worker(active):
    identities = _owned_processes(active)
    confirmed = [dict(identity) for identity in identities]
    if active["job_object"]:
        # The Job Object was populated only with our suspended child; kernel ownership
        # remains valid even if the original root exits or its numeric PID is reused.
        active["job_object"].close()
    else:
        # Kill the owned session while its root identity is still demonstrably ours.
        if identity_alive(active["identity"]):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(active["identity"]["pid"], signal.SIGKILL)
        for identity in reversed(identities):
            if identity_alive(identity):
                with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    psutil.Process(identity["pid"]).kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        active["process"].wait(timeout=5)
    active["log"].close()
    return confirmed


def _public_active(active):
    return {"id": active["job"]["id"], **active["identity"],
            **{key: active[key] for key in ("started_at", "rss_gib", "reserved_gib", "threads",
                                            "cpu_percent_one_core", "cpu_seconds_sampled",
                                            "peak_rss_gib_sampled", "peak_reported_rss_gib", "peak_commit_gib")},
            "observed_descendants": list(active["descendants"].values())}


def _finish(active, status, run_dir, job_hash, error=None):
    _sample_worker(active, time.time())
    exit_code = active["process"].poll()
    cleaned = _cleanup_worker(active)
    if exit_code is None:
        exit_code = active["process"].poll()
    result = {"id": active["job"]["id"], "job_fingerprint": job_hash, "status": status,
              "exit_code": exit_code, "identity": active["identity"],
              "started_at": active["started_at"], "completed_at": time.time(),
              "elapsed_seconds": time.time() - active["started_at"],
              "confirmed_processes_at_cleanup": cleaned,
              "resources": {k: v for k, v in _public_active(active).items()
                            if k not in ("id", "pid", "create_time", "started_at", "observed_descendants")},
              "error": error, "log": str(Path(run_dir) / "jobs" / active["job"]["id"] / "worker.log")}
    atomic_json(Path(run_dir) / "jobs" / result["id"] / "RESULT.json", result)
    return result


def snapshot(run_dir):
    state = read_json(Path(run_dir) / "STATE.json", {})
    active = state.get("active", [])
    return {"run_dir": str(Path(run_dir).resolve()), "status": state.get("status", "not_started"),
            "updated_at": state.get("updated_at"), "counts": state.get("counts", {}),
            "resources": state.get("resources", {}), "throughput_per_hour": state.get("throughput_per_hour"),
            "scheduler_alive": identity_alive(state.get("scheduler_identity")),
            "active": [{"id": item["id"], "pid": item["pid"], "create_time": item["create_time"],
                        "alive": identity_alive(item), "rss_gib": item.get("rss_gib")} for item in active]}


def execute_jobs(jobs, run_dir, *, deadline=None, timeout_seconds=2700,
                 reserve_gib=2.5, reserve_threads=2, target_cpu_percent=85,
                 default_estimate_gib=1.25, sample_interval=1.0, ramp_interval=8.0,
                 warmup_seconds=12.0, peak_margin=1.3, max_idle_seconds=300.0):
    """Run a finite queue with gradual adaptive admission and resumable results.

    deadline stops *admission* only; already launched jobs finish or reach their own
    timeout. No fixed process-count cap exists. Completed/failed/timed-out jobs are
    never silently rerun on resume. Deferred jobs may run when invoked again.
    """
    if (reserve_gib < 0 or type(reserve_threads) is not int or reserve_threads < 0
            or not 0 < target_cpu_percent <= 100 or sample_interval <= 0
            or ramp_interval < 0 or warmup_seconds < 0 or peak_margin < 1 or max_idle_seconds <= 0):
        raise ValueError("Invalid resource policy")
    normalized = _normalize_jobs(jobs, default_estimate_gib, timeout_seconds)
    deadline_at = _deadline_timestamp(deadline)
    run_dir = Path(run_dir).resolve()
    started = time.time()
    contract = _fingerprint(normalized)
    with RunLock(run_dir):
        previous = read_json(run_dir / "STATE.json", {})
        still_alive = [item for item in previous.get("active", []) if identity_alive(item)]
        still_alive += [child for item in previous.get("active", []) for child in item.get("observed_descendants", [])
                        if identity_alive(child)]
        if still_alive:
            raise RunLockedError(f"Previous run still has identified workers; refusing duplicate launch: {still_alive}")
        inputs = read_json(run_dir / "INPUTS.json")
        if inputs and inputs.get("fingerprint") != contract:
            raise ValueError("run_dir belongs to a different job contract; use a new run directory")
        atomic_json(run_dir / "INPUTS.json", {"fingerprint": contract, "jobs": normalized})
        own_identity = process_identity(os.getpid())
        atomic_json(run_dir / "LOCK_OWNER.json", {**own_identity, "started_at": started})
        events = read_json(run_dir / "EVENTS.json", [])
        peaks = read_json(run_dir / "RESOURCE_HISTORY.json", {})
        results, pending, active = {}, [], []
        job_hashes = {job["id"]: _fingerprint(job) for job in normalized}
        for job in normalized:
            old = read_json(run_dir / "jobs" / job["id"] / "RESULT.json")
            if old and old.get("job_fingerprint") != job_hashes[job["id"]]:
                raise ValueError(f"Result contract mismatch for {job['id']}")
            if old and old.get("status") in TERMINAL:
                results[job["id"]] = old
            else:
                pending.append(job)
        policy = dict(reserve_gib=reserve_gib, reserve_threads=reserve_threads,
                      target_cpu_percent=target_cpu_percent, peak_margin=peak_margin)
        config = {**policy, "deadline": deadline_at, "sample_interval": sample_interval,
                  "ramp_interval": ramp_interval, "warmup_seconds": warmup_seconds,
                  "max_idle_seconds": max_idle_seconds, "max_workers": None}
        resources = _system_sample()  # Prime the nonblocking CPU counter.
        first_launch = last_launch = None
        idle_since = started
        last_blocked = None
        signal_handlers = {}
        sample_batch, sample_batch_index = [], 0
        sample_prefix = f"{int(started * 1000)}_{uuid.uuid4().hex[:8]}"

        def event(kind, **data):
            events.append({"time": time.time(), "type": kind, **data})
            atomic_json(run_dir / "EVENTS.json", events)

        def save_state(status):
            counts = {"total": len(normalized), "pending": len(pending), "running": len(active)}
            for result in results.values():
                counts[result["status"]] = counts.get(result["status"], 0) + 1
            finished_this_invocation = sum(result.get("completed_at", 0) >= started for result in results.values()
                                           if result["status"] in TERMINAL)
            state = {"status": status, "started_at": started, "updated_at": time.time(),
                     "scheduler_identity": own_identity, "job_contract": contract,
                     "counts": counts, "active": [_public_active(item) for item in active],
                     "pending_ids": [job["id"] for job in pending], "resources": resources,
                     "policy": config, "resource_history_peak_gib": peaks,
                     "resource_samples_directory": str(run_dir / "resource_samples"),
                     "throughput_per_hour": finished_this_invocation * 3600 / max(time.time() - started, 1e-6)}
            atomic_json(run_dir / "STATE.json", state)
            return state

        def record_sample():
            nonlocal sample_batch, sample_batch_index
            finished = sum(r.get("completed_at", 0) >= started for r in results.values()
                           if r["status"] in TERMINAL)
            sample_batch.append({"time": time.time(), "resources": resources,
                                 "active": [_public_active(item) for item in active],
                                 "completed_this_invocation": finished,
                                 "throughput_per_hour": finished * 3600 / max(time.time() - started, 1e-6)})
            # Bounded atomic chunks retain the full resource trace without rewriting
            # the entire night on every sample or leaving a torn final JSONL record.
            atomic_json(run_dir / "resource_samples" / f"{sample_prefix}_{sample_batch_index:05d}.json", sample_batch)
            if len(sample_batch) >= 30:
                sample_batch = []
                sample_batch_index += 1

        def defer_all(status):
            for job in pending:
                result = {"id": job["id"], "job_fingerprint": job_hashes[job["id"]],
                          "status": status, "identity": None, "started_at": None,
                          "completed_at": time.time(), "exit_code": None}
                results[job["id"]] = result
                atomic_json(run_dir / "jobs" / job["id"] / "RESULT.json", result)
            pending.clear()

        def interrupted(signum, _frame):
            raise KeyboardInterrupt(f"Scheduler interrupted by signal {signum}")

        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, interrupted)
        event("scheduler_started", identity=own_identity, policy=config, resumed_results=len(results))
        save_state("running")
        try:
            while pending or active:
                now = time.time()
                for item in list(active):
                    _sample_worker(item, now)
                    code = item["process"].poll()
                    status = "completed" if code == 0 else "failed" if code is not None else None
                    if status is None and now - item["started_at"] >= item["job"]["timeout_seconds"]:
                        status = "timed_out"
                    if status:
                        result = _finish(item, status, run_dir, job_hashes[item["job"]["id"]])
                        results[result["id"]] = result
                        active.remove(item)
                        group = item["job"]["resource_group"]
                        peak = max(item["peak_rss_gib_sampled"], item["peak_reported_rss_gib"], item["peak_commit_gib"])
                        peaks[group] = max(peaks.get(group, 0), peak)
                        atomic_json(run_dir / "RESOURCE_HISTORY.json", peaks)
                        event("job_finished", id=result["id"], status=status, elapsed_seconds=result["elapsed_seconds"],
                              peak_memory_gib=peak, exit_code=result["exit_code"])
                        idle_since = time.time()
                resources = _system_sample()
                resources["own_cpu_percent"] = sum(item["cpu_percent_one_core"] for item in active) / resources["logical_cpus"]
                resources["own_rss_gib"] = sum(item["rss_gib"] for item in active)
                now = time.time()
                if deadline_at is not None and now >= deadline_at and pending:
                    event("admission_deadline_reached", deferred_ids=[job["id"] for job in pending])
                    defer_all("deferred_deadline")
                ramp_ready = (not active or (now - last_launch >= ramp_interval and now - first_launch >= warmup_seconds))
                if pending and ramp_ready:
                    decision = None
                    for job in pending:
                        check = admission_decision(job, active, resources, peaks, **policy)
                        if check["allowed"]:
                            decision = (job, check)
                            break
                    if decision:
                        job, check = decision
                        pending.remove(job)
                        try:
                            item = _launch(job, run_dir / "jobs" / job["id"], check["reserved_gib"])
                        except Exception as exc:
                            result = {"id": job["id"], "job_fingerprint": job_hashes[job["id"]], "status": "failed",
                                      "identity": None, "started_at": now, "completed_at": time.time(),
                                      "exit_code": None, "error": f"launch: {type(exc).__name__}: {exc}"}
                            results[job["id"]] = result
                            atomic_json(run_dir / "jobs" / job["id"] / "RESULT.json", result)
                            event("job_launch_failed", id=job["id"], error=result["error"])
                        else:
                            active.append(item)
                            first_launch = first_launch or item["started_at"]
                            last_launch = item["started_at"]
                            event("job_started", id=job["id"], identity=item["identity"], admission=check,
                                  threads=job["threads"], concurrent_workers=len(active))
                        last_blocked = None
                        idle_since = time.time()
                    else:
                        blocked = {job["id"]: admission_decision(job, active, resources, peaks, **policy)["reasons"]
                                   for job in pending}
                        if blocked != last_blocked:
                            event("admission_waiting", reasons=blocked)
                            last_blocked = blocked
                        if not active and now - idle_since >= max_idle_seconds:
                            event("idle_resource_deadline_reached", deferred_ids=[job["id"] for job in pending])
                            defer_all("deferred_resource")
                save_state("running")
                record_sample()
                if pending or active:
                    time.sleep(sample_interval)
        except BaseException as exc:
            for item in list(active):
                try:
                    result = _finish(item, "interrupted", run_dir, job_hashes[item["job"]["id"]], repr(exc))
                    results[result["id"]] = result
                finally:
                    active.remove(item)
            defer_all("deferred_interrupted")
            event("scheduler_interrupted", error=repr(exc))
            save_state("interrupted")
            raise
        finally:
            # Cleanup still runs if a result/state write itself fails during the
            # exception path. Never let an I/O error strand the other workers.
            for item in list(active):
                with contextlib.suppress(Exception):
                    _cleanup_worker(item)
                active.remove(item)
            for sig, previous_handler in signal_handlers.items():
                signal.signal(sig, previous_handler)
        final_status = "completed" if all(r["status"] == "completed" for r in results.values()) else "partial"
        ordered = [results[job["id"]] for job in normalized]
        atomic_json(run_dir / "RESULTS.json", ordered)
        event("scheduler_finished", status=final_status)
        state = save_state(final_status)
        return {"status": final_status, "run_dir": str(run_dir), "results": ordered, "state": state}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--jobs", type=Path, help="JSON array of job objects")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--deadline", help="timezone-aware ISO timestamp; stops new launches only")
    args = parser.parse_args()
    if args.snapshot:
        print(json.dumps(snapshot(args.snapshot), ensure_ascii=False))
    elif args.jobs and args.run_dir:
        result = execute_jobs(read_json(args.jobs), args.run_dir, deadline=args.deadline)
        print(json.dumps({"status": result["status"], "counts": result["state"]["counts"]}, ensure_ascii=False))
    else:
        parser.error("use --snapshot RUN_DIR, or --jobs JSON --run-dir RUN_DIR [--deadline ISO]")


if __name__ == "__main__":
    main()
