"""Strict K=4 CJ-OM runner for the sealed E235 source capsule.

The script is intended for a clean Linux/CPU or GPU worker.  It never uses
outer-valid labels to fit any member, mixture, or residual.  Existing
in-sample E235 member predictions are not accepted.  The source module is
loaded by hash and its own ``fit_predict`` contract performs the fixed inner
selection/refit on each cross-fit training block.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "distribution.py"
DATA = ROOT / "dataset.npz"
PROTOCOL = ROOT / "protocol.json"
FREEZE = ROOT / "FREEZE.json"
OUT = ROOT / "run"
WORKERS = int(os.environ.get("CJ_OM_WORKERS", "8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _job(task):
    """Run one frozen member fit in a fresh process and save its state."""
    import importlib.util
    import torch

    dev, kind, block, member, fit_ids, eval_ids, recipe, seed = task
    ds = np.load(DATA, allow_pickle=False)
    X, y, names = ds["X"], ds["y"], [str(x) for x in ds["names"]]
    spec = importlib.util.spec_from_file_location(f"sealed_distribution_{dev}_{kind}_{block}_{member}", SOURCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pred, meta = mod.fit_predict(recipe, X[np.asarray(fit_ids)], y[np.asarray(fit_ids)], X[np.asarray(eval_ids)],
                                 seed=int(seed), feature_names=names)
    if pred.shape != (len(eval_ids), 2) or not np.isfinite(pred).all():
        raise RuntimeError(f"invalid prediction {dev}/{kind}/{block}/{member}")
    out_dir = OUT / "jobs" / dev / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"b{block:02d}_m{member:02d}"
    np.savez_compressed(out_dir / f"{stem}.npz", eval_ids=np.asarray(eval_ids, dtype="<i8"), pred=pred)
    clean = {k: v for k, v in meta.items() if not isinstance(v, np.ndarray)}
    clean["device"] = "cpu_source_contract"
    clean["fit_ids_sha256"] = hashlib.sha256(np.asarray(fit_ids, dtype="<i8").tobytes()).hexdigest()
    clean["eval_ids_sha256"] = hashlib.sha256(np.asarray(eval_ids, dtype="<i8").tobytes()).hexdigest()
    (out_dir / f"{stem}.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    exported = getattr(mod, "EXPORTED_CHECKPOINT", None)
    if exported is not None:
        torch.save({"checkpoint": exported, "torch_rng": torch.get_rng_state()}, out_dir / f"{stem}.pt")
    return {"dev": dev, "kind": kind, "block": block, "member": member, "rows": len(eval_ids), "selected_epochs": clean.get("selected_epochs")}


def _make_tasks(freeze, ds, protocol):
    X, y = ds["X"], ds["y"]
    tasks = []
    for dev in ("dev0", "dev1", "dev2"):
        fold = freeze["folds"][dev]
        train_ids = [int(x) for x in protocol["splits"][dev]["train"]]
        valid_ids = [int(x) for x in protocol["splits"][dev]["valid"]]
        blocks = fold["blocks"]
        for b, held in enumerate(blocks):
            held = [int(x) for x in held]
            fit = sorted(set(train_ids) - set(held))
            for m, e in enumerate(freeze["experts"][dev]):
                tasks.append((dev, "oof", b, m, fit, held, e["recipe"], int(e["seed"])))
        for m, e in enumerate(freeze["experts"][dev]):
            tasks.append((dev, "refit", 0, m, train_ids, valid_ids, e["recipe"], int(e["seed"])))
    return tasks


def _solve_simplex(P, y, omit, lam=0.01):
    keep = [j for j in range(P.shape[1]) if j != omit]
    A = np.asarray(P[:, keep], dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    n = len(keep)
    # Deterministic projected-gradient solve; no SciPy/network dependency.
    def project(v):
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        rho = np.nonzero(u - cssv / (np.arange(len(v)) + 1) > 0)[0]
        if len(rho) == 0:
            raise RuntimeError("simplex projection failed")
        theta = cssv[rho[-1]] / float(rho[-1] + 1)
        return np.maximum(v - theta, 0.0)
    # The gradient Lipschitz bound is fixed by this matrix, not tuned on any
    # outer role.  A bounded 4000-step solve is part of the frozen recipe.
    gram = (A.T @ A) / len(yy) + lam * np.eye(n)
    lipschitz = max(float(np.linalg.eigvalsh(gram)[-1]), lam)
    step = 1.0 / lipschitz
    w = np.full(n, 1.0 / n)
    for _ in range(4000):
        grad = (A.T @ (A @ w - yy)) / len(yy) + lam * w
        new = project(w - step * grad)
        if np.max(np.abs(new - w)) <= 1e-12:
            w = new
            break
        w = new
    if not np.isfinite(w).all() or abs(w.sum() - 1.0) > 1e-8:
        raise RuntimeError(f"simplex solve failed omit={omit}")
    full = np.zeros(P.shape[1], dtype=np.float64)
    full[keep] = w
    return full


def _metric(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / np.abs(y).sum())


def _assemble(freeze, protocol):
    ds = np.load(DATA, allow_pickle=False)
    y = ds["y"]
    all_results = {}
    for dev in ("dev0", "dev1", "dev2"):
        train = np.asarray(protocol["splits"][dev]["train"], dtype=int)
        valid = np.asarray(protocol["splits"][dev]["valid"], dtype=int)
        P = np.full((len(train), 13), np.nan)
        pos = {int(r): i for i, r in enumerate(train)}
        for b in range(4):
            for m in range(13):
                z = np.load(OUT / "jobs" / dev / "oof" / f"b{b:02d}_m{m:02d}.npz")
                ids = z["eval_ids"].astype(int)
                P[[pos[int(i)] for i in ids], m] = z["pred"][:, 1]
        if not np.isfinite(P).all():
            raise RuntimeError(f"OOF incomplete {dev}")
        # Existing parent OOF is only a fixed baseline; it is not used to train experts.
        parent_file = ROOT / "parents_w07" / dev / "predictions.npz"
        par = np.load(parent_file, allow_pickle=False)
        parent_oof = par["train_oof"][:, 1]
        parent_valid = par["valid_pred"][:, 1]
        if len(parent_oof) != len(train) or len(parent_valid) != len(valid):
            raise RuntimeError(f"parent alignment mismatch {dev}")
        weights = np.stack([_solve_simplex(P, y[train, 1], q) for q in range(13)])
        cj_oof = np.column_stack([P[:, [j for j in range(13) if j != q]] @ weights[q, [j for j in range(13) if j != q]] for q in range(13)]).mean(1)
        D = P - parent_oof[:, None]
        Z = np.column_stack([np.ones(len(train)), parent_oof, cj_oof])
        proj = np.linalg.lstsq(Z, D, rcond=None)[0]
        Dorth = D - Z @ proj
        target_resid = y[train, 1] - cj_oof
        beta = np.linalg.solve(Dorth.T @ Dorth + 0.01 * np.eye(13), Dorth.T @ target_resid)
        Q = np.full((len(valid), 13), np.nan)
        for m in range(13):
            z = np.load(OUT / "jobs" / dev / "refit" / f"b00_m{m:02d}.npz")
            Q[:, m] = z["pred"][:, 1]
        cj_valid = np.column_stack([Q[:, [j for j in range(13) if j != q]] @ weights[q, [j for j in range(13) if j != q]] for q in range(13)]).mean(1)
        Zv = np.column_stack([np.ones(len(valid)), parent_valid, cj_valid])
        correction = (Q - parent_valid[:, None] - Zv @ proj) @ beta
        candidate = cj_valid + correction
        result = {
            "dev": dev,
            "fold_train_rows": len(train), "fold_valid_rows": len(valid),
            "parent_time_wmape": _metric(y[valid, 1], parent_valid),
            "equal_time_wmape": _metric(y[valid, 1], Q.mean(1)),
            "cj_time_wmape": _metric(y[valid, 1], cj_valid),
            "cj_om_time_wmape": _metric(y[valid, 1], candidate),
            "deltas_vs_parent": {
                "equal": _metric(y[valid, 1], parent_valid) - _metric(y[valid, 1], Q.mean(1)),
                "cj": _metric(y[valid, 1], parent_valid) - _metric(y[valid, 1], cj_valid),
                "cj_om": _metric(y[valid, 1], parent_valid) - _metric(y[valid, 1], candidate),
            },
            "weights_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
            "oof_prediction_sha256": hashlib.sha256(P.tobytes()).hexdigest(),
            "outer_prediction_sha256": hashlib.sha256(Q.tobytes()).hexdigest(),
            "outer_labels_read_for_metric_only": True,
        }
        (OUT / f"RESULT_{dev}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        all_results[dev] = result
    agg = {"schema": "cj_om_k4_result_v1", "folds": all_results, "candidate_zip": None,
           "candidate_rule": "no ZIP unless >=2/3 deltas positive and mean CJ-OM gain >0.000128",
           "source_sha256": sha256(SOURCE), "dataset_sha256": sha256(DATA), "protocol_sha256": sha256(PROTOCOL)}
    (OUT / "RESULT.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return agg


def main():
    if not all(p.exists() for p in (SOURCE, DATA, PROTOCOL, FREEZE)):
        raise FileNotFoundError("source/data/protocol/freeze capsule incomplete")
    freeze = _load_json(FREEZE)
    if sha256(SOURCE) != freeze["source_sha256"] or sha256(DATA) != freeze["dataset_sha256"] or sha256(PROTOCOL) != freeze["protocol_sha256"]:
        raise RuntimeError("freeze hash mismatch")
    OUT.mkdir(parents=True, exist_ok=True)
    start = datetime.now(timezone.utc).isoformat()
    (OUT / "RUNNING.json").write_text(json.dumps({"created_utc": start, "workers": WORKERS, "jobs": 3 * (4 * 13 + 13)}, indent=2) + "\n", encoding="utf-8")
    tasks = _make_tasks(freeze, np.load(DATA, allow_pickle=False), _load_json(PROTOCOL))
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(WORKERS, 8)) as ex:
        futures = [ex.submit(_job, t) for t in tasks]
        done = 0
        for f in concurrent.futures.as_completed(futures):
            f.result(); done += 1
            if done % 13 == 0: print(json.dumps({"completed_jobs": done, "total": len(tasks)}), flush=True)
    result = _assemble(freeze, _load_json(PROTOCOL))
    (OUT / "COMPLETED.json").write_text(json.dumps({"completed_utc": datetime.now(timezone.utc).isoformat(), "result": result}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "RUNNING.json").unlink(missing_ok=True)
    print(json.dumps({"status": "COMPLETED", "result": str(OUT / "RESULT.json")}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        (OUT / "FAILED.json").write_text(json.dumps({"traceback": traceback.format_exc()}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
