"""Round18: fold-local ratio expert with minimum-epoch selector fix.

Each outer fold fits the V7A/MDV2 proxy only on its training rows. A fresh
positive expert learns y_time / proxy_time and reconstructs held-out duration.
The reconstructed expert is appended to the frozen six ProductTime experts;
Iron is untouched. All comparisons are local exact deltas versus T2 base6.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import numpy as np
from threadpoolctl import threadpool_limits

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE = ROOT / "pool"
text = SRC.read_text(encoding="utf-8")
head = text.split("T0 = time.time()")[0]
ns = {"__name__": "round18_ratio_min_epoch"}
exec(compile(head, str(SRC), "exec"), ns)

# Round18 uses the copied distribution module whose inner selector cannot
# choose zero epochs. Keep the overnight driver/data boundary unchanged.
PATCHED_DIST = ROOT / "distribution_min_epoch.py"
_dist_spec = importlib.util.spec_from_file_location("distribution_min_epoch", PATCHED_DIST)
_dist = importlib.util.module_from_spec(_dist_spec)
_dist_spec.loader.exec_module(_dist)
ns["D"] = _dist
PATCH_SHA256 = hashlib.sha256(PATCHED_DIST.read_bytes()).hexdigest()

FOLDS = ("dev0", "dev1", "dev2")
SEEDS = (260951, 260952)
CONFIGS = ("ratio16", "ratio32")
BASE_MEMBERS = [("base", s) for s in (260927, 260928, 260931, 260932, 260933, 260934)]
OUT = ROOT / "round18_ratio_min_epoch.json"
LOG = ROOT / "round18_stdout.log"
ANCHOR_CACHE = ROOT / "round18_fold_local_anchor.npz"


def say(msg: str):
    line = str(msg)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def cfg18(tag):
    r = json.loads(json.dumps(ns["BASE"]))
    r["target_scope"] = "time"
    r["mode"] = "median_mae"
    r["width"] = 16 if tag == "ratio16" else 32
    r["depth"] = 2
    r["backbone"] = "additive"
    r["pair_names"] = json.loads(json.dumps(ns["P0"]))
    r["interaction_kind"] = "product_augmented"
    return r

# The anchor is fitted once per outer fold on training rows only. This is the
# same legal inner-data boundary used to produce the fold-local development
# proxy; no held-out targets enter the anchor or ratio fit.
def build_anchor():
    if ANCHOR_CACHE.exists():
        with np.load(ANCHOR_CACHE, allow_pickle=False) as z:
            if all(k in z.files for k in ("folds", "train0", "valid0", "train1", "valid1", "train2", "valid2")):
                return
    from core import Anchor
    arrays = {}
    for i, fold in enumerate(FOLDS):
        tr, va = ns["FOLDS"][fold]
        train_df = ns["frames"].iloc[tr].copy()
        valid_df = ns["frames"].iloc[va].copy()
        say("ROUND18 anchor fit %s train=%d valid=%d" % (fold, len(tr), len(va)))
        with threadpool_limits(limits=1):
            model = Anchor(historical=False).fit(train_df)
            at = np.asarray(model.predict(train_df)[:, 1], dtype=float)
            av = np.asarray(model.predict(valid_df)[:, 1], dtype=float)
        if not np.isfinite(at).all() or not np.isfinite(av).all() or (at <= 0).any() or (av <= 0).any():
            raise ValueError("non-finite/non-positive fold-local anchor")
        arrays[f"train{i}"] = at
        arrays[f"valid{i}"] = av
    np.savez_compressed(ANCHOR_CACHE, folds=np.asarray(FOLDS), **arrays)


def anchor_arrays(fold):
    i = FOLDS.index(fold)
    with np.load(ANCHOR_CACHE, allow_pickle=False) as z:
        return z[f"train{i}"].copy(), z[f"valid{i}"].copy()


def cache_path(tag, seed, fold):
    return CACHE / f"round18_ratio__{tag}__{seed}__{fold}.npz"


def fit_one(job):
    tag, seed, fold = job
    path = cache_path(tag, seed, fold)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if "ratio" in z.files and np.isfinite(z["ratio"]).all() and (z["ratio"] > 0).all():
                return job, True, "cached"
    try:
        tr, va = ns["FOLDS"][fold]
        anchor_tr, anchor_va = anchor_arrays(fold)
        y_ratio = np.asarray(ns["Y"][tr], dtype=float).copy()
        y_ratio[:, 1] = np.asarray(ns["Y"][tr, 1], dtype=float) / anchor_tr
        if not np.isfinite(y_ratio).all() or (y_ratio[:, 1] <= 0).any():
            raise ValueError("invalid ratio targets")
        with threadpool_limits(limits=1):
            pred, meta = ns["D"].fit_predict(
                cfg18(tag), ns["X"][tr], y_ratio, ns["X"][va],
                seed=seed, feature_names=ns["NAMES"])
        ratio = np.asarray(pred[:, 1], dtype=float)
        if not np.isfinite(ratio).all() or (ratio <= 0).any():
            raise ValueError("invalid ratio predictions")
        selected = int(meta.get("selected_epochs", -1))
        minimum = int(meta.get("minimum_inner_training_epochs", cfg18(tag).get("min_epochs", -1)))
        if selected < minimum or selected <= 0:
            raise ValueError(f"illegal selected_epochs={selected} minimum={minimum}")
        np.savez_compressed(path, ratio=ratio, anchor_valid=anchor_va,
                            selected_epochs=np.asarray(selected, dtype=int),
                            actual_epochs=np.asarray(int(meta.get("inner", {}).get("actual_epochs", -1)), dtype=int),
                            minimum_epochs=np.asarray(minimum, dtype=int),
                            target_sha256=hashlib.sha256(np.ascontiguousarray(y_ratio[:, 1]).tobytes()).hexdigest())
        return job, True, {"selected_epochs": selected, "minimum_epochs": minimum}
    except Exception as e:
        return job, False, "%s: %s" % (type(e).__name__, str(e)[:240])


def load_ratio(tag, seed, fold):
    with np.load(cache_path(tag, seed, fold), allow_pickle=False) as z:
        return z["ratio"].copy()


def evaluate():
    rows = []
    summary = {}
    for tag, seed in zip(CONFIGS, SEEDS):
        for fold in FOLDS:
            y = np.asarray(ns["Y"][ns["FOLDS"][fold][1], 1], dtype=float)
            mdv2 = np.asarray(ns["MDV2"][fold], dtype=float)
            parent_experts = [np.asarray(ns["cached_time"](t, s, fold), dtype=float) for t, s in BASE_MEMBERS]
            ratio = load_ratio(tag, seed, fold)
            with np.load(cache_path(tag, seed, fold), allow_pickle=False) as cache_z:
                anchor_valid = cache_z["anchor_valid"].copy()
                selected_epochs = int(cache_z["selected_epochs"])
                minimum_epochs = int(cache_z["minimum_epochs"])
            expert = anchor_valid * ratio
            parent = 0.5 * mdv2 + 0.5 * np.mean(parent_experts, axis=0)
            candidate = 0.5 * mdv2 + 0.5 * np.mean(parent_experts + [expert], axis=0)
            ep = np.abs(y - parent); ec = np.abs(y - candidate)
            p_w = float(ep.sum() / np.abs(y).sum())
            c_w = float(ec.sum() / np.abs(y).sum())
            score_delta = float(50.0 * (p_w - c_w))
            rows.append({
                "fold": fold, "candidate": f"base6_plus_{tag}_ratio_expert",
                "seed": seed, "score_delta_vs_base6": score_delta,
                "mae_delta_vs_base6": float(ec.mean() - ep.mean()),
                "parent_time_wmape": p_w, "candidate_time_wmape": c_w,
                "expert_time_wmape": float(np.abs(y-expert).sum()/np.abs(y).sum()),
                "ratio_min": float(np.min(ratio)), "ratio_max": float(np.max(ratio)),
                "anchor_valid_min": float(np.min(anchor_valid)), "anchor_valid_max": float(np.max(anchor_valid)),
                "selected_epochs": selected_epochs, "minimum_epochs": minimum_epochs,
                "finite": bool(np.isfinite(candidate).all()), "positive": bool((candidate > 0).all()),
                "count": int(len(y)),
            })
        rr = [r for r in rows if r["candidate"] == f"base6_plus_{tag}_ratio_expert"]
        ds = [r["score_delta_vs_base6"] for r in rr]
        summary[tag] = {
            "seed": seed, "fold_deltas": ds, "mean": float(np.mean(ds)),
            "all_fold_positive": bool(all(x > 0 for x in ds)),
            "valid": bool(all(r["finite"] and r["positive"] for r in rr)),
        }
    return rows, summary


def main():
    say("ROUND18 start configs=%s seeds=%s workers=%s comparison=LOCAL_BASE6_ONLY" % (CONFIGS, SEEDS, ns["WORKERS"]))
    build_anchor()
    jobs = [(tag, seed, fold) for tag, seed in zip(CONFIGS, SEEDS) for fold in FOLDS]
    ok = bad = 0
    with ThreadPoolExecutor(max_workers=ns["WORKERS"]) as ex:
        for job, good, detail in ex.map(fit_one, jobs):
            if good:
                ok += 1; say("ROUND18 fit ok %s detail=%s" % (job, detail))
            else:
                bad += 1; say("ROUND18 FIT-FAIL %s detail=%s" % (job, detail))
    say("ROUND18 fits ok=%d bad=%d" % (ok, bad))
    if bad:
        raise RuntimeError("Round18 fit failures: %d" % bad)
    rows, summary = evaluate()
    for r in rows:
        say("ROUND18 %s %s score_delta=%+.9f mae_delta=%+.9f" % (r["fold"], r["candidate"], r["score_delta_vs_base6"], r["mae_delta_vs_base6"]))
    result = {
        "round": 18,
        "proposal": str(ROOT / "ROUND18_PROPOSAL.json"),
        "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; never official score.",
        "anchor": "Fold-local core.Anchor(historical=False) V7A proxy fit on each outer training subset; no held-out labels.",
        "distribution_patch": "minimum-epoch selector; zero-epoch selection disabled",
        "distribution_patch_sha256": PATCH_SHA256,
        "rows": rows, "summary": summary,
        "no_zip": True, "no_test_labels": True, "no_official_score": True, "no_rl": True,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    say("ROUND18 done; no candidate ZIP created")


if __name__ == "__main__":
    main()
