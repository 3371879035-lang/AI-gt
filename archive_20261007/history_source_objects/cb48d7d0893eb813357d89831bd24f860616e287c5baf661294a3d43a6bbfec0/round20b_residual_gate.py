"""Round20B: low-capacity residual-gated Attention branch.

The branch keeps the frozen additive/product representation and adds a
zero-initialized, tanh-bounded pair residual correction. It is evaluated only
on the three legal local development folds against the exact frozen T2 base6
parent. No test labels, official score, RL, ZIP, or upload are involved.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, json, importlib.util
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE = ROOT / "pool"
PATCHED_DIST = ROOT / "distribution_residual_gate.py"
head = SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns = {"__name__": "round20b_residual_gate"}
exec(compile(head, str(SRC), "exec"), ns)
spec = importlib.util.spec_from_file_location("distribution_residual_gate", PATCHED_DIST)
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)
ns["D"] = D

FOLDS = ("dev0", "dev1", "dev2")
SEEDS = (260955, 260956)
CONFIGS = ("rg12", "rg20")
BASE_MEMBERS = [("base", s) for s in (260927, 260928, 260931, 260932, 260933, 260934)]
OUT = ROOT / "round20b_residual_gate.json"
LOG = ROOT / "round20b_stdout.log"
CURVES = ROOT / "round20b_curves.json"
PATCH_SHA256 = hashlib.sha256(PATCHED_DIST.read_bytes()).hexdigest()

def say(msg: str):
    line = str(msg)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")

def cfg20(tag):
    r = json.loads(json.dumps(ns["BASE"]))
    r["target_scope"] = "time"
    r["mode"] = "median_mae"
    r["width"] = 12 if tag == "rg12" else 20
    r["depth"] = 2
    r["backbone"] = "additive"
    r["pair_names"] = json.loads(json.dumps(ns["P0"]))
    r["interaction_kind"] = "residual_gate"
    r["min_epochs"] = max(80, int(r.get("min_epochs", 80)))
    r["epochs"] = max(240, int(r.get("epochs", 240)))
    return r

def cache_path(tag, seed, fold):
    return CACHE / f"round20b_rg__{tag}__{seed}__{fold}.npz"

def curve_path(tag, seed, fold):
    return ROOT / f"round20b_curve__{tag}__{seed}__{fold}.json"

def fit_one(job):
    tag, seed, fold = job
    path = cache_path(tag, seed, fold)
    cpath = curve_path(tag, seed, fold)
    if path.exists() and cpath.exists():
        try:
            with np.load(path, allow_pickle=False) as z:
                if "time" in z.files and np.isfinite(z["time"]).all() and (z["time"] > 0).all():
                    return job, True, {"cached": True, "selected_epochs": int(z["selected_epochs"])}
        except Exception:
            pass
    try:
        tr, va = ns["FOLDS"][fold]
        with threadpool_limits(limits=1):
            pred, meta = D.fit_predict(cfg20(tag), ns["X"][tr], ns["Y"][tr], ns["X"][va], seed=seed, feature_names=ns["NAMES"])
        time_pred = np.asarray(pred[:, 1], dtype=float)
        selected = int(meta.get("selected_epochs", -1))
        minimum = int(meta.get("minimum_inner_training_epochs", cfg20(tag)["min_epochs"]))
        if selected < minimum or selected <= 0:
            raise ValueError(f"illegal selected_epochs={selected}, minimum={minimum}")
        if not np.isfinite(time_pred).all() or (time_pred <= 0).any():
            raise ValueError("invalid residual-gate predictions")
        np.savez_compressed(path, time=time_pred, selected_epochs=np.asarray(selected, dtype=int), minimum_epochs=np.asarray(minimum, dtype=int), train_rows=np.asarray(len(tr), dtype=int), valid_rows=np.asarray(len(va), dtype=int))
        cpath.write_text(json.dumps({"job": list(job), "selected_epochs": selected, "minimum_epochs": minimum, "inner": meta.get("inner", {}), "final_curve": meta.get("curve", []), "recipe": cfg20(tag), "trainable_parameters": meta.get("trainable_parameters"), "backbone_parameters": meta.get("backbone_parameters"), "fitted_state_sha256": meta.get("fitted_state_sha256")}, ensure_ascii=False, indent=2), encoding="utf-8")
        return job, True, {"selected_epochs": selected, "minimum_epochs": minimum, "trainable_parameters": meta.get("trainable_parameters")}
    except Exception as e:
        return job, False, f"{type(e).__name__}: {str(e)[:240]}"

def load_pred(tag, seed, fold):
    with np.load(cache_path(tag, seed, fold), allow_pickle=False) as z:
        return z["time"].copy(), int(z["selected_epochs"]), int(z["minimum_epochs"])

def evaluate():
    rows, summary = [], {}
    for tag, seed in zip(CONFIGS, SEEDS):
        for fold in FOLDS:
            y = np.asarray(ns["Y"][ns["FOLDS"][fold][1], 1], dtype=float)
            parent = ns["pred_of"](BASE_MEMBERS, fold)
            candidate_experts = [np.asarray(ns["cached_time"]("base", s, fold), dtype=float) for s in (260927,260928,260931,260932,260933,260934)]
            pred, selected, minimum = load_pred(tag, seed, fold)
            candidate = 0.5 * ns["MDV2"][fold] + 0.5 * np.mean(candidate_experts + [pred], axis=0)
            ep, ec = np.abs(y-parent), np.abs(y-candidate)
            p_w, c_w = float(ep.sum()/np.abs(y).sum()), float(ec.sum()/np.abs(y).sum())
            rows.append({"fold": fold, "candidate": f"base6_plus_{tag}_fresh1", "seed": seed, "score_delta_vs_base6": float(50*(p_w-c_w)), "mae_delta_vs_base6": float(ec.mean()-ep.mean()), "parent_time_wmape": p_w, "candidate_time_wmape": c_w, "selected_epochs": selected, "minimum_epochs": minimum, "finite": bool(np.isfinite(candidate).all()), "positive": bool((candidate>0).all()), "count": int(len(y))})
        rr = [r for r in rows if r["candidate"] == f"base6_plus_{tag}_fresh1"]
        ds = [r["score_delta_vs_base6"] for r in rr]
        summary[tag] = {"seed": seed, "fold_deltas": ds, "mean": float(np.mean(ds)), "worst_fold": float(min(ds)), "all_fold_positive": bool(all(d > 0 for d in ds)), "valid": bool(all(r["finite"] and r["positive"] for r in rr))}
    return rows, summary

def main():
    say(f"ROUND20B start configs={CONFIGS} seeds={SEEDS} workers={ns['WORKERS']} comparison=LOCAL_BASE6_ONLY")
    jobs = [(tag, seed, fold) for tag, seed in zip(CONFIGS, SEEDS) for fold in FOLDS]
    ok = bad = 0
    with ThreadPoolExecutor(max_workers=ns["WORKERS"]) as ex:
        for job, good, detail in ex.map(fit_one, jobs):
            if good:
                ok += 1; say(f"ROUND20B fit ok {job} detail={detail}")
            else:
                bad += 1; say(f"ROUND20B FIT-FAIL {job} detail={detail}")
    say(f"ROUND20B fits ok={ok} bad={bad}")
    if bad:
        raise RuntimeError(f"Round20B fit failures: {bad}")
    rows, summary = evaluate()
    curves = {}
    for tag, seed in zip(CONFIGS, SEEDS):
        for fold in FOLDS:
            cp = curve_path(tag, seed, fold)
            curves[f"{tag}/{seed}/{fold}"] = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {"missing": True}
    CURVES.write_text(json.dumps(curves, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in rows: say(f"ROUND20B {r['fold']} {r['candidate']} score_delta={r['score_delta_vs_base6']:+.9f} mae_delta={r['mae_delta_vs_base6']:+.9f} selected_epochs={r['selected_epochs']}")
    result = {"round":"20B", "proposal":str(ROOT/"ROUND20B_PROPOSAL.json"), "distribution_patch_sha256":PATCH_SHA256, "rows":rows, "summary":summary, "comparison_boundary":"LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; no official score/test labels.", "curve_artifact":str(CURVES), "no_zip":True, "no_test_labels":True, "no_official_score":True, "no_rl":True}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    say("ROUND20B done; no candidate ZIP created")

if __name__ == "__main__": main()
