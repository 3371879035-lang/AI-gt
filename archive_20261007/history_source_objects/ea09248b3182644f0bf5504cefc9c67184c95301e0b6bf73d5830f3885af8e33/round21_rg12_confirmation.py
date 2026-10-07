"""Round21: independent fresh-seed confirmation of residual-gated rg12.

This is a local-only exact held-out development-fold experiment against the
frozen T2 base6 parent. It uses the same additive residual_gate recipe as
Round20B rg12, but two new seeds. No test labels, official score, RL, ZIP,
or upload are involved.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, importlib.util, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE = ROOT / "pool"
PATCHED_DIST = ROOT / "distribution_residual_gate.py"
head = SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns = {"__name__": "round21_rg12_confirmation"}
exec(compile(head, str(SRC), "exec"), ns)
spec = importlib.util.spec_from_file_location("distribution_residual_gate", PATCHED_DIST)
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)
ns["D"] = D

FOLDS = ("dev0", "dev1", "dev2")
SEEDS = (260957, 260958)
CONFIGS = ("rg12_s1", "rg12_s2")
BASE_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)
BASE_MEMBERS = [("base", s) for s in BASE_SEEDS]
OUT = ROOT / "round21_rg12_confirmation.json"
LOG = ROOT / "round21_stdout.log"
CURVES = ROOT / "round21_curves.json"
PATCH_SHA256 = hashlib.sha256(PATCHED_DIST.read_bytes()).hexdigest()


def say(msg: str):
    line = str(msg)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def cfg21():
    r = json.loads(json.dumps(ns["BASE"]))
    r["target_scope"] = "time"
    r["mode"] = "median_mae"
    r["width"] = 12
    r["depth"] = 2
    r["backbone"] = "additive"
    r["pair_names"] = json.loads(json.dumps(ns["P0"]))
    r["interaction_kind"] = "residual_gate"
    r["min_epochs"] = max(80, int(r.get("min_epochs", 80)))
    r["epochs"] = max(240, int(r.get("epochs", 240)))
    return r


RECIPE = cfg21()


def cache_path(seed, fold):
    return CACHE / f"round21_rg12__{seed}__{fold}.npz"


def curve_path(seed, fold):
    return ROOT / f"round21_curve__rg12__{seed}__{fold}.json"


def fit_one(job):
    seed, fold = job
    path = cache_path(seed, fold)
    cpath = curve_path(seed, fold)
    try:
        tr, va = ns["FOLDS"][fold]
        with threadpool_limits(limits=1):
            pred, meta = D.fit_predict(RECIPE, ns["X"][tr], ns["Y"][tr], ns["X"][va], seed=seed, feature_names=ns["NAMES"])
        time_pred = np.asarray(pred[:, 1], dtype=float)
        train_time = np.asarray(meta["train_predictions"][:, 1], dtype=float)
        selected = int(meta.get("selected_epochs", -1))
        minimum = int(meta.get("minimum_inner_training_epochs", RECIPE["min_epochs"]))
        actual = int(meta.get("inner", {}).get("actual_epochs", -1))
        if selected < minimum or selected < 80:
            raise ValueError(f"illegal selected_epochs={selected}, minimum={minimum}")
        if not np.isfinite(time_pred).all() or (time_pred <= 0).any():
            raise ValueError("invalid residual-gate predictions")
        if not np.isfinite(train_time).all() or (train_time <= 0).any():
            raise ValueError("invalid train predictions")
        np.savez_compressed(path, time=time_pred, train_time=train_time,
                            selected_epochs=np.asarray(selected, dtype=int),
                            actual_epochs=np.asarray(actual, dtype=int),
                            minimum_epochs=np.asarray(minimum, dtype=int),
                            train_rows=np.asarray(len(tr), dtype=int), valid_rows=np.asarray(len(va), dtype=int))
        cpath.write_text(json.dumps({"job": [seed, fold], "selected_epochs": selected,
                                     "actual_epochs": actual, "minimum_epochs": minimum,
                                     "inner": meta.get("inner", {}), "final_curve": meta.get("curve", []),
                                     "recipe": RECIPE, "trainable_parameters": meta.get("trainable_parameters"),
                                     "backbone_parameters": meta.get("backbone_parameters"),
                                     "fitted_state_sha256": meta.get("fitted_state_sha256"),
                                     "optimization_steps": meta.get("optimization_steps"),
                                     "training_data_sha256": meta.get("training_data_sha256")}, ensure_ascii=False, indent=2), encoding="utf-8")
        return job, True, {"selected_epochs": selected, "actual_epochs": actual,
                           "minimum_epochs": minimum, "trainable_parameters": meta.get("trainable_parameters")}
    except Exception as e:
        return job, False, f"{type(e).__name__}: {str(e)[:300]}"


def load_pred(seed, fold):
    with np.load(cache_path(seed, fold), allow_pickle=False) as z:
        return z["time"].copy(), z["train_time"].copy(), int(z["selected_epochs"]), int(z["actual_epochs"]), int(z["minimum_epochs"])


def evaluate():
    rows, summary = [], {}
    for tag, seed in zip(CONFIGS, SEEDS):
        for fold in FOLDS:
            tr, va = ns["FOLDS"][fold]
            y = np.asarray(ns["Y"][va, 1], dtype=float)
            ytr = np.asarray(ns["Y"][tr, 1], dtype=float)
            parent = ns["pred_of"](BASE_MEMBERS, fold)
            experts = [np.asarray(ns["cached_time"]("base", s, fold), dtype=float) for s in BASE_SEEDS]
            pred, train_pred, selected, actual, minimum = load_pred(seed, fold)
            candidate = 0.5 * ns["MDV2"][fold] + 0.5 * np.mean(experts + [pred], axis=0)
            ep, ec = np.abs(y - parent), np.abs(y - candidate)
            p_w, c_w = float(ep.sum() / np.abs(y).sum()), float(ec.sum() / np.abs(y).sum())
            model_train_w = float(np.abs(ytr - train_pred).sum() / np.abs(ytr).sum())
            expert_outer_w = float(np.abs(y - pred).sum() / np.abs(y).sum())
            rows.append({"fold": fold, "candidate": f"base6_plus_{tag}", "seed": seed,
                         "score_delta_vs_base6": float(50 * (p_w - c_w)),
                         "mae_delta_vs_base6": float(ec.mean() - ep.mean()),
                         "parent_time_wmape": p_w, "candidate_time_wmape": c_w,
                         "expert_outer_time_wmape": expert_outer_w,
                         "model_train_time_wmape": model_train_w,
                         "train_outer_gap_wmape": float(expert_outer_w - model_train_w),
                         "selected_epochs": selected, "actual_epochs": actual, "minimum_epochs": minimum,
                         "finite": bool(np.isfinite(candidate).all()), "positive": bool((candidate > 0).all()),
                         "count": int(len(y))})
        rr = [r for r in rows if r["candidate"] == f"base6_plus_{tag}"]
        ds = [r["score_delta_vs_base6"] for r in rr]
        summary[tag] = {"seed": seed, "fold_deltas": ds, "mean": float(np.mean(ds)),
                        "worst_fold": float(min(ds)), "all_fold_positive": bool(all(d > 0 for d in ds)),
                        "valid": bool(all(r["finite"] and r["positive"] and r["selected_epochs"] >= 80 for r in rr)),
                        "selected_epochs": [r["selected_epochs"] for r in rr],
                        "train_outer_gap_wmape": [r["train_outer_gap_wmape"] for r in rr]}
    return rows, summary


def main():
    say(f"ROUND21 start configs={CONFIGS} seeds={SEEDS} workers={ns['WORKERS']} comparison=LOCAL_BASE6_ONLY")
    jobs = [(seed, fold) for seed in SEEDS for fold in FOLDS]
    ok = bad = 0
    with ThreadPoolExecutor(max_workers=ns["WORKERS"]) as ex:
        for job, good, detail in ex.map(fit_one, jobs):
            if good:
                ok += 1; say(f"ROUND21 fit ok {job} detail={detail}")
            else:
                bad += 1; say(f"ROUND21 FIT-FAIL {job} detail={detail}")
    say(f"ROUND21 fits ok={ok} bad={bad}")
    if bad:
        raise RuntimeError(f"Round21 fit failures: {bad}")
    rows, summary = evaluate()
    curves = {}
    for seed in SEEDS:
        for fold in FOLDS:
            cp = curve_path(seed, fold)
            curves[f"rg12/{seed}/{fold}"] = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {"missing": True}
    CURVES.write_text(json.dumps(curves, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in rows:
        say(f"ROUND21 {r['fold']} {r['candidate']} score_delta={r['score_delta_vs_base6']:+.9f} mae_delta={r['mae_delta_vs_base6']:+.9f} selected_epochs={r['selected_epochs']} train_outer_gap={r['train_outer_gap_wmape']:+.9f}")
    result = {"round": "21", "proposal": str(ROOT / "ROUND21_PROPOSAL.json"),
              "distribution_patch_sha256": PATCH_SHA256, "rows": rows, "summary": summary,
              "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; no official score/test labels.",
              "curve_artifact": str(CURVES), "no_zip": True, "no_test_labels": True,
              "no_official_score": True, "no_rl": True, "seeds": list(SEEDS),
              "recipe": RECIPE}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    say("ROUND21 done; no candidate ZIP created")


if __name__ == "__main__":
    main()
