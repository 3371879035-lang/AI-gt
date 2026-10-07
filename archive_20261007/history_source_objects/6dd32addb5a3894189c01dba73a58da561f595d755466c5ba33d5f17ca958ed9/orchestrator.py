from __future__ import annotations
import argparse, hashlib, importlib, json, os, subprocess, threading, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

WORKERS = 8
THREADS_PER_WORKER = 2
FORBIDDEN_TOKENS = ("outer", "test", "query_y", "query_target", "label", "truth")
REQUIRED_CAPSULE_KEYS = {
    "schema", "fit_tokens", "query_tokens", "fit_targets", "fit_parent_oof", "query_parent",
    "fold_train_0", "fold_hold_0", "fold_train_1", "fold_hold_1", "fold_train_2", "fold_hold_2",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_capsule(path: Path) -> dict[str, Any]:
    import numpy as np
    z = np.load(path, allow_pickle=False)
    keys = set(z.files)
    bad = sorted(k for k in keys if any(tok in k.lower() for tok in FORBIDDEN_TOKENS))
    if bad:
        raise ValueError(f"forbidden capsule fields in {path.name}: {bad}")
    if keys != REQUIRED_CAPSULE_KEYS:
        raise ValueError(f"capsule keys mismatch for {path.name}: missing={sorted(REQUIRED_CAPSULE_KEYS-keys)} extra={sorted(keys-REQUIRED_CAPSULE_KEYS)}")
    schema = z["schema"].reshape(-1).tolist()
    if len(schema) != 1 or schema[0] != "strict_program_capsule_v12":
        raise ValueError(f"unexpected capsule schema for {path.name}: {schema}")
    x, q, y, po, qp = (np.asarray(z[k]) for k in ("fit_tokens", "query_tokens", "fit_targets", "fit_parent_oof", "query_parent"))
    if x.ndim != 2 or q.ndim != 2 or q.shape[1] != x.shape[1] or y.shape != (len(x), 2) or po.shape != y.shape or qp.shape != (len(q), 2):
        raise ValueError(f"capsule shape contract failed for {path.name}")
    folds = []
    for i in range(3):
        tr = np.asarray(z[f"fold_train_{i}"], dtype=np.int64)
        hold = np.asarray(z[f"fold_hold_{i}"], dtype=np.int64)
        if len(set(tr.tolist()) & set(hold.tolist())) or np.any(tr < 0) or np.any(hold < 0) or np.any(tr >= len(x)) or np.any(hold >= len(x)):
            raise ValueError(f"fold overlap/range failed for {path.name}, fold {i}")
        folds.append(hold)
    if sorted(np.concatenate(folds).tolist()) != list(range(len(x))):
        raise ValueError(f"OOF holdout coverage failed for {path.name}")
    return {"path": str(path), "sha256": sha256(path), "n_fit": int(len(x)), "n_query": int(len(q)), "n_features": int(x.shape[1]), "inner_folds": 3, "query_labels_loaded": False}


def preflight(manifest_path: Path) -> dict[str, Any]:
    m = _json(manifest_path)
    if m.get("schema") != "gpu_group_benchmark_manifest_v1":
        raise ValueError("manifest schema")
    root = manifest_path.parent
    admission = root / m.get("admission_path", "ADMISSION.json")
    static = root / m.get("static_audit_path", "STATIC_AUDIT.json")
    if not admission.exists() or not static.exists():
        raise ValueError("ADMISSION.json and STATIC_AUDIT.json are required before launch")
    a, s = _json(admission), _json(static)
    if a.get("status") != "ADMITTED_FOR_REAL_RUN":
        raise ValueError(f"admission status is {a.get('status')!r}")
    if s.get("status") != "PASS":
        raise ValueError(f"static audit status is {s.get('status')!r}")
    if a.get("query_labels_loaded", False) or a.get("outer_labels_uploaded", False) or s.get("query_labels_loaded", False):
        raise ValueError("admission/audit advertises query or outer labels")
    if int(a.get("cloud_workers", WORKERS)) != WORKERS or int(a.get("cloud_threads_per_worker", THREADS_PER_WORKER)) != THREADS_PER_WORKER:
        raise ValueError("cloud worker configuration is not 8x2")
    module_name = m.get("worker_module")
    if not module_name:
        raise ValueError("worker_module required")
    jobs = m.get("jobs", [])
    if not jobs:
        raise ValueError("jobs must be nonempty after source freeze")
    capsules = []
    seen = set()
    for job in jobs:
        for k in ("job_id", "capsule"):
            if k not in job: raise ValueError(f"job missing {k}")
        if job["job_id"] in seen: raise ValueError("duplicate job_id")
        seen.add(job["job_id"])
        cp = (root / job["capsule"]).resolve()
        if not cp.exists(): raise ValueError(f"missing capsule {cp}")
        capsules.append(audit_capsule(cp))
    worker_file = root / (module_name.replace(".", os.sep) + ".py")
    if not worker_file.exists(): raise ValueError(f"worker module file missing: {worker_file}")
    worker_hash = sha256(worker_file)
    if m.get("worker_sha256") and m["worker_sha256"] != worker_hash:
        raise ValueError("worker sha256 does not match manifest")
    return {"schema": m["schema"], "status": "PREFLIGHT_PASS", "workers": WORKERS, "threads_per_worker": THREADS_PER_WORKER, "effective_threads": WORKERS * THREADS_PER_WORKER, "worker_module": module_name, "worker_sha256": worker_hash, "capsules": capsules, "job_count": len(jobs), "query_labels_loaded": False, "outer_labels_uploaded": False}


def init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = str(THREADS_PER_WORKER)
    os.environ["MKL_NUM_THREADS"] = str(THREADS_PER_WORKER)
    try:
        import torch
        torch.set_num_threads(THREADS_PER_WORKER)
        torch.set_num_interop_threads(THREADS_PER_WORKER)
    except Exception:
        pass


def run_one(task: dict[str, Any]) -> dict[str, Any]:
    module = importlib.import_module(task["worker_module"])
    if not hasattr(module, "run_task"):
        raise AttributeError("worker module must expose run_task(task)")
    result = module.run_task(task)
    if not isinstance(result, dict):
        raise TypeError("run_task must return a dict")
    return result


def probe_gpu() -> dict[str, Any]:
    cmd = ["nvidia-smi", "--query-gpu=timestamp,name,driver_version,utilization.gpu,memory.used,memory.total,power.draw", "--format=csv,noheader,nounits"]
    try:
        raw = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=5).strip()
        fields = [x.strip() for x in raw.splitlines()[0].split(",")]
        return {"timestamp": fields[0], "name": fields[1], "driver": fields[2], "gpu_util_pct": float(fields[3]), "memory_used_mib": float(fields[4]), "memory_total_mib": float(fields[5]), "power_w": float(fields[6])}
    except Exception as e:
        return {"probe_error": repr(e)}


def monitor(stop: threading.Event, samples: list[dict[str, Any]], interval: float = 2.0) -> None:
    while not stop.is_set():
        samples.append(probe_gpu())
        stop.wait(interval)


def run(manifest_path: Path, out: Path) -> dict[str, Any]:
    m = _json(manifest_path)
    check = preflight(manifest_path)
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for raw in m["jobs"]:
        t = dict(raw); t["worker_module"] = m["worker_module"]; t["capsule"] = str((manifest_path.parent / raw["capsule"]).resolve()); tasks.append(t)
    samples: list[dict[str, Any]] = []; stop = threading.Event(); mon = threading.Thread(target=monitor, args=(stop, samples), daemon=True); mon.start()
    started = time.time(); completed = []
    ctx = get_context("spawn")
    try:
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=ctx, initializer=init_worker) as pool:
            futures = {pool.submit(run_one, t): t for t in tasks}
            for fut in as_completed(futures):
                task = futures[fut]; end = time.time()
                try: result = {"status": "COMPLETED", "result": fut.result()}
                except Exception as e: result = {"status": "FAILED", "error": repr(e), "traceback": traceback.format_exc()}
                result.update({"job_id": task["job_id"], "finished_unix": end, "elapsed_s": end - started})
                completed.append(result)
    finally:
        stop.set(); mon.join(timeout=5)
    elapsed = max(time.time() - started, 1e-9)
    result = {"schema": "gpu_group_benchmark_result_v1", "status": "COMPLETED" if all(x["status"] == "COMPLETED" for x in completed) else "PARTIAL_OR_FAILED", "preflight": check, "workers": WORKERS, "threads_per_worker": THREADS_PER_WORKER, "effective_threads": WORKERS * THREADS_PER_WORKER, "job_count": len(tasks), "completed_count": sum(x["status"] == "COMPLETED" for x in completed), "elapsed_s": elapsed, "throughput_jobs_per_s": len(completed) / elapsed, "gpu_samples": samples, "jobs": completed, "query_labels_loaded": False, "outer_labels_uploaded": False, "candidate_zip_created": False}
    (out / "RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--out", default="benchmark_run"); ap.add_argument("--run", action="store_true"); args = ap.parse_args()
    manifest = Path(args.manifest).resolve()
    if not args.run: print(json.dumps(preflight(manifest), ensure_ascii=False, indent=2))
    else: print(json.dumps(run(manifest, Path(args.out).resolve()), ensure_ascii=False, indent=2))

