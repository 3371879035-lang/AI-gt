"""Persistent fit-only feedback batch entry for the learned projection branch.

Scientific label is intentionally ``single_selection_oof``: the same fit-only
fold observations select actions and estimate them, so this is not nested OOF.
No query/outer target is loaded or accepted.
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
V18 = HERE if (HERE / "projection_core.py").exists() else HERE.parent / "strict_projection_v18"
sys.path.insert(0, str(V18))
from projection_core import train_candidate_with_parent
from controller import FeedbackController, STATUS, corrected_wmape, sha_obj

REQUIRED = {"schema", "X_fit", "y_fit", "parent_fit_oof", "fold_train_0", "fold_hold_0",
            "fold_train_1", "fold_hold_1", "fold_train_2", "fold_hold_2"}
OPTIONAL_DEPLOYMENT = {"X_query", "parent_query"}

def capsule(path: str | Path) -> dict:
    z = np.load(path, allow_pickle=False)
    fields = set(z.files)
    if not REQUIRED.issubset(fields) or fields - REQUIRED - OPTIONAL_DEPLOYMENT:
        raise ValueError({"fields": sorted(fields), "unexpected": sorted(fields - REQUIRED - OPTIONAL_DEPLOYMENT)})
    if str(z["schema"].reshape(-1)[0]) not in {"strict_projection_v18", "strict_projection_capsule_v18"}:
        raise ValueError("capsule schema")
    X, y, p = z["X_fit"], z["y_fit"], z["parent_fit_oof"]
    if X.ndim != 2 or X.shape[1] != 22 or y.shape != (len(X), 2) or p.shape != y.shape:
        raise ValueError("fit shape")
    folds = []
    for i in range(3):
        tr, ho = np.asarray(z[f"fold_train_{i}"], dtype=np.int64), np.asarray(z[f"fold_hold_{i}"], dtype=np.int64)
        if not len(tr) or not len(ho) or set(tr.tolist()) & set(ho.tolist()): raise ValueError("fold")
        if min(tr) < 0 or max(tr) >= len(X) or min(ho) < 0 or max(ho) >= len(X): raise ValueError("fold bounds")
        folds.append((tr, ho))
    # Deployment arrays are intentionally not read; no query target key is allowed.
    if any(k.lower() in {"y_query", "query_y", "y_outer", "outer_y"} for k in fields):
        raise ValueError("forbidden target field")
    return {"X": X.astype(np.float32), "y": y.astype(np.float32), "parent": p.astype(np.float32), "folds": folds,
            "capsule_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}

def _job(arg: tuple) -> dict:
    action, X, y, parent, tr, ho, seed, outdir, threads = arg
    os.environ["OMP_NUM_THREADS"] = str(threads); os.environ["MKL_NUM_THREADS"] = str(threads)
    try:
        r = train_candidate_with_parent(action["spec"], X[tr], y[tr], parent[tr], X[ho], parent[ho],
                                        int(seed), outdir, steps_a=60, steps_b=60, steps_hard=120)
        pred = np.asarray(r["pred"], dtype=np.float64)
        c = corrected_wmape(pred, y[ho])
        parent_score = corrected_wmape(parent[ho], y[ho])
        gain = parent_score - c
        return {"status": STATUS, "observed": True, "action_id": action["action_id"],
                "state_before": action["state_before"], "segment": action["segment"],
                "fold": int(seed), "candidate_wmape": c.tolist(), "parent_wmape": parent_score.tolist(),
                "gain": gain.tolist(), "utility": float(gain.mean()), "checkpoint": str(Path(outdir) / "checkpoint.pt"),
                "restore_max_abs": float(r["restore_max_abs"]), "restore_bitwise": bool(r["restore_bitwise"]),
                "spec": action["spec"]}
    except Exception as e:
        return {"status": STATUS, "observed": False, "action_id": action["action_id"],
                "state_before": action["state_before"], "segment": action["segment"], "fold": int(seed),
                "gain": None, "utility": None, "failed": repr(e), "spec": action["spec"]}

def run(cap_path: str, out_path: str, segments: int = 4, workers: int = 8, threads: int = 2,
        candidates_per_segment: int = 3) -> dict:
    d = capsule(cap_path); out = Path(out_path); out.mkdir(parents=True, exist_ok=True)
    ctrl_path = out / "controller_state.json"
    ctrl = FeedbackController.load(ctrl_path) if ctrl_path.exists() else FeedbackController(seed=20261005)
    seen_actions = set(r["action_id"] for r in ctrl.state["observations"])
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as pool:
        for seg in range(int(ctrl.state["step"]), int(segments)):
            actions = ctrl.propose(seg, candidates_per_segment)
            if any(a["action_id"] in seen_actions for a in actions): raise RuntimeError("action id repeated")
            futures = []
            for ai, action in enumerate(actions):
                for fi, (tr, ho) in enumerate(d["folds"]):
                    od = out / f"segment_{seg:03d}" / action["action_id"][:16] / f"fold_{fi:02d}"
                    futures.append(pool.submit(_job, (action, d["X"], d["y"], d["parent"], tr, ho,
                                                       20261005 + seg * 1000 + ai * 10 + fi, str(od), threads)))
            rows = [f.result() for f in futures]
            # Aggregate all fold observations, while retaining every fold row for replay.
            for action in actions:
                ar = [r for r in rows if r["action_id"] == action["action_id"]]
                valid = [r for r in ar if r.get("observed", False) and r.get("gain") is not None]
                g = np.mean([r["gain"] for r in valid], axis=0).tolist() if valid else None
                action_row = {**action, "observed": bool(valid), "gain": g,
                              "utility": float(np.mean(g)) if g is not None else None,
                              "fold_observations": ar, "failed_folds": len(ar)-len(valid), "spec": action["spec"]}
                ctrl.observe([action_row], seg)
                seen_actions.add(action["action_id"])
            ctrl.save(ctrl_path)
            # Verify persistence in a separate Python process before the next segment.
            chk = subprocess.run([sys.executable, str(HERE / "restore_check.py"), "--state", str(ctrl_path)],
                                 check=True, capture_output=True, text=True)
            restore_record = json.loads(chk.stdout)
            (out / f"segment_{seg:03d}.json").write_text(json.dumps({"status": STATUS, "segment": seg,
                "controller_state": ctrl.state_hash(), "actions": actions, "all_observations": rows,
                "unknown_outcomes": [], "query_targets_loaded": False, "outer_targets_loaded": False,
                "fresh_process_restore": restore_record},
                indent=2, ensure_ascii=False), encoding="utf-8")
    result = {"status": STATUS, "science_status": "RESEARCH_ONLY_NO_OUTER_SCORE",
              "controller_state": ctrl.state_hash(), "observations": len(ctrl.state["observations"]),
              "query_targets_loaded": False, "outer_targets_loaded": False,
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / "RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--cap"); ap.add_argument("--out"); ap.add_argument("--segments", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--candidates-per-segment", type=int, default=3); ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    if a.audit:
        d = capsule(a.cap)
        print(json.dumps({"capsule_sha256": d["capsule_sha256"], "X_fit_shape": list(d["X"].shape),
                          "y_fit_shape": list(d["y"].shape), "parent_fit_oof_shape": list(d["parent"].shape),
                          "fold_sizes": [[int(len(t)), int(len(h))] for t, h in d["folds"]],
                          "query_targets_loaded": False, "outer_targets_loaded": False,
                          "status": STATUS}, ensure_ascii=False))
    else:
        print(json.dumps(run(a.cap, a.out, a.segments, a.workers, a.threads, a.candidates_per_segment), ensure_ascii=False))
if __name__ == "__main__": main()
