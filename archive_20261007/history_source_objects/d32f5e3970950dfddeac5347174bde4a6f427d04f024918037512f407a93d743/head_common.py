"""File/role checks shared by the finite head preparation and one-job worker."""
from __future__ import annotations
import hashlib
import json
import os
import socket
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError("Bound artifact changed: " + str(path))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError("Preserve existing differing evidence: " + str(path))
        return
    temporary = path.with_name(path.name + "." + str(os.getpid()) + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def identity():
    import psutil
    process = psutil.Process(os.getpid())
    return dict(pid=process.pid, created=process.create_time(), exe=process.exe(), cmdline=process.cmdline())


def offline():
    def deny(*args, **kwargs):
        raise RuntimeError("This own-FIT head phase has no network")
    socket.socket.connect = deny
    socket.create_connection = deny


def sources(session):
    root = Path(session["snapshot"]).resolve()
    for name, expected in session["sources"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Source path escaped its frozen snapshot")
        check(path, expected)


def verify_cache(sessionpath, ready_path=None):
    sessionpath = Path(sessionpath).resolve()
    session = read(sessionpath)
    ready_path = Path(ready_path or sessionpath.with_name("READY.json")).resolve()
    ready = read(ready_path)
    if session["schema"] != "strict_W07_inner_nested_cache_v1" or ready["schema"] != "strict_calibrated_W07_inner_cache_ready_v1":
        raise ValueError("This continuation only admits the fixed inner cache v1")
    if ready["status"] != "READY" or ready["sources"] != session["sources"]:
        raise ValueError("Cache is not READY for the frozen source session")
    if Path(ready["session_path"]).resolve() != sessionpath:
        raise ValueError("READY points to a different cache session")
    check(sessionpath, ready["session_sha256"])
    for key in ("required_job_count", "completed_job_count"):
        if ready[key] != 378:
            raise ValueError("All 378 cache jobs must be complete")
    if ready["all_required_jobs_complete"] is not True or ready["blind_artifact_gate_passed"] is not True or ready["inner_only"] is not True:
        raise ValueError("Cache completion/blind-inner gate absent")
    sources(session)
    gatepath = Path(ready["data_output_gate_path"])
    check(gatepath, ready["data_output_gate_sha256"])
    gate = read(gatepath)
    if gate["passed"] is not True or gate["sources"] != session["sources"] or gate["session_sha256"] != sha(sessionpath):
        raise ValueError("Data output gate differs from the current cache session")
    if gate["labels_read_by_assembler"] is not False or gate["outer_metrics_read"] is not False or len(gate["folds"]) != 3:
        raise ValueError("Assembler label/outer scope or fold count differs")
    return session, ready, gate


def packet(path, expected_fields):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(expected_fields):
            raise ValueError("Forbidden or missing capsule fields: " + str(path))
        return {name: data[name].copy() for name in data.files}


def verify_head_session(path):
    path = Path(path).resolve()
    session = read(path)
    if session["schema"] != "C063_two_risk_inner_head_session_v1" or session["job_count"] != 6 or session["no_outer_jobs"] is not True:
        raise ValueError("Wrong finite six-head session")
    sources(session)
    check(session["cache_session_path"], session["cache_session_sha256"])
    check(session["cache_READY_path"], session["cache_READY_sha256"])
    cache, _, _ = verify_cache(session["cache_session_path"], session["cache_READY_path"])
    if cache["sources"] != session["cache_sources"]:
        raise ValueError("Cache source contract changed after head freeze")
    check(session["matched_session_path"], session["matched_session_sha256"])
    matched = read(session["matched_session_path"])
    if matched["sources"] != session["matched_sources"]:
        raise ValueError("Actual matched source contract changed")
    sources(matched)
    check(session["engineering_gate_path"], session["engineering_gate_sha256"])
    gate = read(session["engineering_gate_path"])
    if gate["passed"] is not True or gate["cache_session_sha256"] != session["cache_session_sha256"] or gate["source_hashes"] != session["sources"]:
        raise ValueError("Head engineering gate does not bind the frozen sources/cache")
    check(session["tiny_gate_path"], session["tiny_gate_sha256"])
    check(session["continuation_source_gate_path"], session["continuation_source_gate_sha256"])
    for origin in session["origins"]:
        for stem in ("job", "context", "warm_checkpoint", "warm_metadata", "actual_control_RESULT",
                     "actual_control_model", "actual_control_prediction", "actual_control_curves"):
            check(origin[stem + "_path"], origin[stem + "_sha256"])
        check(origin["parent_metadata_path"], origin["parent_metadata_sha256"])
    return session
