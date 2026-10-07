"""Round20: pre-registered recipe mutation batch, local-only.

Frozen parent is T2_6seed_ProductTime base6. Five fixed recipe mutations are
run with two fresh seeds on the three existing development folds. Every fit
uses only its outer training rows; no test labels or official scores enter.
No candidate ZIP is produced.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, importlib.util, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE = ROOT / "pool"
OUT = ROOT / "round20_recipe_mutations.json"
LOG = ROOT / "round20_stdout.log"
PATCHED_DIST = ROOT / "distribution_min_epoch.py"
FOLDS = ("dev0", "dev1", "dev2")
CONFIGS = ("p6", "prod", "lr5", "lr2", "wd1")
SEEDS = (260953, 260954)
BASE_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)

# Import only the data/fold/cache definitions from the driver; do not invoke
# its long-running main loop. This preserves its established fold protocol.
head = SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns = {"__name__": "round20_recipe_mutations"}
exec(compile(head, str(SRC), "exec"), ns)
_spec = importlib.util.spec_from_file_location("round20_distribution_min_epoch", PATCHED_DIST)
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)
PATCH_SHA256 = hashlib.sha256(PATCHED_DIST.read_bytes()).hexdigest()


def say(msg: str):
    line = str(msg)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def cfg20(tag: str):
    r = json.loads(json.dumps(ns["BASE"]))
    # Keep all target/data fields inherited from frozen parent recipe.
    if tag == "p6":
        r["pair_names"] = ns["P0"] + [["hot_air_temp", "coke_rate"],
                                        ["furnace_throat_temp", "all_quality"],
                                        ["air_press_ratio", "spout_no"]]
    elif tag == "prod":
        r["interaction_kind"] = "product"
    elif tag == "lr5":
        r["learning_rate"] = 5e-4
    elif tag == "lr2":
        r["learning_rate"] = 2e-3
    elif tag == "wd1":
        r["weight_decay"] = 1e-2
    else:
        raise KeyError(tag)
    return r


def cache_path(tag, seed, fold):
    return CACHE / f"round20_recipe__{tag}__{seed}__{fold}.npz"


def fit_one(job):
    tag, seed, fold = job
    path = cache_path(tag, seed, fold)
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as z:
                if all(k in z.files for k in ("time", "train_time", "selected_epochs")):
                    if np.isfinite(z["time"]).all() and (z["time"] > 0).all():
                        return job, True, {"cached": True, "selected_epochs": int(z["selected_epochs"])}
        except Exception:
            pass
    try:
        tr, va = ns["FOLDS"][fold]
        recipe = cfg20(tag)
        with threadpool_limits(limits=1):
            pred, meta = D.fit_predict(recipe, ns["X"][tr], ns["Y"][tr],
                                       ns["X"][va], seed=seed,
                                       feature_names=ns["NAMES"])
        t = np.asarray(pred[:, 1], dtype=float)
        train_pred = np.asarray(meta["train_predictions"][:, 1], dtype=float)
        selected = int(meta.get("selected_epochs", -1))
        minimum = int(meta.get("minimum_inner_training_epochs", recipe.get("min_epochs", -1)))
        if selected < minimum or selected <= 0:
            raise ValueError(f"illegal selected_epochs={selected}, minimum={minimum}")
        if not np.isfinite(t).all() or (t <= 0).any() or not np.isfinite(train_pred).all() or (train_pred <= 0).any():
            raise ValueError("non-finite/non-positive predictions")
        inner = meta.get("inner", {})
        curve = inner.get("curve", []) if isinstance(inner, dict) else []
        curve_sha = hashlib.sha256(json.dumps(curve, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        train_y = np.asarray(ns["Y"][tr][:, 1], dtype=float)
        valid_y = np.asarray(ns["Y"][va][:, 1], dtype=float)
        train_wmape = float(np.abs(train_y - train_pred).sum() / np.abs(train_y).sum())
        valid_wmape = float(np.abs(valid_y - t).sum() / np.abs(valid_y).sum())
        np.savez_compressed(path,
                            time=t, train_time=train_pred,
                            selected_epochs=np.asarray(selected, dtype=int),
                            minimum_epochs=np.asarray(minimum, dtype=int),
                            actual_epochs=np.asarray(int(inner.get("actual_epochs", -1)), dtype=int),
                            train_wmape=np.asarray(train_wmape), valid_wmape=np.asarray(valid_wmape),
                            curve_sha256=np.asarray(curve_sha),
                            target_sha256=np.asarray(hashlib.sha256(np.ascontiguousarray(train_y).tobytes()).hexdigest()))
        detail = {"cached": False, "selected_epochs": selected, "minimum_epochs": minimum,
                  "actual_epochs": int(inner.get("actual_epochs", -1)),
                  "train_wmape": train_wmape, "valid_wmape": valid_wmape,
                  "curve_points": len(curve), "curve_sha256": curve_sha,
                  "train_rows": int(len(tr)), "valid_rows": int(len(va)),
                  "parameters": int(meta.get("trainable_parameters", -1)),
                  "runtime_seconds": float(meta.get("runtime_seconds", -1.0))}
        return job, True, detail
    except Exception as e:
        return job, False, "%s: %s" % (type(e).__name__, str(e)[:400])


def load_fit(tag, seed, fold):
    with np.load(cache_path(tag, seed, fold), allow_pickle=False) as z:
        return z["time"].copy(), z["train_time"].copy(), {
            "selected_epochs": int(z["selected_epochs"]),
            "minimum_epochs": int(z["minimum_epochs"]),
            "actual_epochs": int(z["actual_epochs"]),
            "train_wmape": float(z["train_wmape"]),
            "valid_wmape": float(z["valid_wmape"]),
            "curve_sha256": str(z["curve_sha256"]),
        }


def evaluate():
    rows, summary = [], {}
    for tag in CONFIGS:
        for fold in FOLDS:
            tr, va = ns["FOLDS"][fold]
            y = np.asarray(ns["Y"][va][:, 1], dtype=float)
            parent_experts = [np.asarray(ns["cached_time"]("base", s, fold), dtype=float) for s in BASE_SEEDS]
            parent = 0.5 * np.asarray(ns["MDV2"][fold], dtype=float) + 0.5 * np.mean(parent_experts, axis=0)
            fitted = []
            fit_details = []
            for seed in SEEDS:
                pred, train_pred, d = load_fit(tag, seed, fold)
                fitted.append(pred); fit_details.append(d)
            candidate = 0.5 * np.asarray(ns["MDV2"][fold], dtype=float) + 0.5 * np.mean(parent_experts + fitted, axis=0)
            ep, ec = np.abs(y - parent), np.abs(y - candidate)
            p_w, c_w = float(ep.sum()/np.abs(y).sum()), float(ec.sum()/np.abs(y).sum())
            delta = float(50.0 * (p_w - c_w))
            rows.append({
                "fold": fold, "candidate": f"base6_plus_{tag}_fresh2", "seeds": list(SEEDS),
                "score_delta_vs_base6": delta, "mae_delta_vs_base6": float(ec.mean()-ep.mean()),
                "parent_time_wmape": p_w, "candidate_time_wmape": c_w,
                "finite": bool(np.isfinite(candidate).all()), "positive": bool((candidate > 0).all()),
                "count": int(len(y)), "fit_details": fit_details,
                "train_outer_gap_wmape": [float(d["valid_wmape"]-d["train_wmape"]) for d in fit_details],
                "train_wmape": [float(d["train_wmape"]) for d in fit_details],
                "valid_wmape": [float(d["valid_wmape"]) for d in fit_details],
            })
        rr = [r for r in rows if r["candidate"] == f"base6_plus_{tag}_fresh2"]
        ds = [r["score_delta_vs_base6"] for r in rr]
        all_epochs = [e for r in rr for d in r["fit_details"] for e in [d["selected_epochs"]]]
        gaps = [g for r in rr for g in r["train_outer_gap_wmape"]]
        summary[tag] = {
            "seeds": list(SEEDS), "fold_deltas": ds, "mean": float(np.mean(ds)),
            "worst_fold": float(np.min(ds)), "all_fold_positive": bool(all(d > 0 for d in ds)),
            "valid": bool(all(r["finite"] and r["positive"] for r in rr)),
            "selected_epochs": all_epochs, "min_selected_epochs": int(min(all_epochs)),
            "mean_train_outer_gap_wmape": float(np.mean(gaps)),
            "max_train_outer_gap_wmape": float(np.max(gaps)),
        }
    return rows, summary


def main():
    LOG.write_text("", encoding="utf-8")
    say(f"ROUND20 start configs={CONFIGS} seeds={SEEDS} workers={ns['WORKERS']} comparison=LOCAL_BASE6_ONLY")
    say(f"ROUND20 distribution_patch_sha256={PATCH_SHA256}")
    jobs = [(tag, seed, fold) for tag in CONFIGS for seed in SEEDS for fold in FOLDS]
    ok = bad = 0
    with ThreadPoolExecutor(max_workers=ns["WORKERS"]) as ex:
        for job, good, detail in ex.map(fit_one, jobs):
            if good:
                ok += 1; say(f"ROUND20 fit ok {job} detail={detail}")
            else:
                bad += 1; say(f"ROUND20 FIT-FAIL {job} detail={detail}")
    say(f"ROUND20 fits ok={ok} bad={bad}")
    if bad:
        raise RuntimeError(f"Round20 fit failures: {bad}")
    rows, summary = evaluate()
    for r in rows:
        say(f"ROUND20 {r['fold']} {r['candidate']} score_delta={r['score_delta_vs_base6']:+.9f} mae_delta={r['mae_delta_vs_base6']:+.9f} gap={r['train_outer_gap_wmape']}")
    result = {
        "round": 20,
        "proposal": str(ROOT / "ROUND20_PROPOSAL.json"),
        "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; never official score.",
        "parent": "T2_6seed_ProductTime_base6_frozen",
        "configs": list(CONFIGS), "seeds": list(SEEDS), "folds": list(FOLDS),
        "distribution_patch_sha256": PATCH_SHA256,
        "rows": rows, "summary": summary,
        "no_zip": True, "no_test_labels": True, "no_official_score": True, "no_rl": True,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    say("ROUND20 done; no candidate ZIP created")

if __name__ == "__main__":
    main()
