"""Round30-C: independent third ratio32 product-augmented seed confirmation against frozen R25.\n\nThe only learned addition is one fresh fold-local ratio32 residual expert (seed 260969).\nThe candidate is fixed before scoring: 0.5*MDV2 + 0.5*mean(base6 + rg12 seeds 260957/260958 + ratio32 seed 260960 + fresh ratio32 seed 260969).\nNo post-hoc weighting, test labels, official score, RL, ZIP, or upload.\n"""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json
import importlib.util
import numpy as np
from threadpoolctl import threadpool_limits

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE = ROOT / "pool"
text = SRC.read_text(encoding="utf-8")
head = text.split("T0 = time.time()")[0]
ns = {"__name__": "round30c_fresh_ratio32_confirmation"}
exec(compile(head, str(SRC), "exec"), ns)
PATCHED_DIST = ROOT / "distribution_min_epoch.py"
_dist_spec = importlib.util.spec_from_file_location("distribution_min_epoch_r24", PATCHED_DIST)
_dist = importlib.util.module_from_spec(_dist_spec)
_dist_spec.loader.exec_module(_dist)
ns["D"] = _dist
PATCH_SHA256 = hashlib.sha256(PATCHED_DIST.read_bytes()).hexdigest()

FOLDS = ("dev0", "dev1", "dev2")
BASE_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)
RG_SEEDS = (260957, 260958)
FRESH_SEED = 260969
OUT = ROOT / "round30c_fresh_ratio32_confirmation.json"
LOG = ROOT / "round30c_stdout.log"
ANCHOR_CACHE = ROOT / "round18_fold_local_anchor.npz"
TAG = "ratio32"
CACHE_TAG = "round30c_ratio32"


def say(msg):
    line = str(msg)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def cfg():
    r = json.loads(json.dumps(ns["BASE"]))
    r["target_scope"] = "time"
    r["mode"] = "median_mae"
    r["width"] = 32
    r["depth"] = 2
    r["backbone"] = "additive"
    r["pair_names"] = json.loads(json.dumps(ns["P0"]))
    r["interaction_kind"] = "product_augmented"
    return r


def anchor_arrays(fold):
    i = FOLDS.index(fold)
    with np.load(ANCHOR_CACHE, allow_pickle=False) as z:
        return z[f"train{i}"].copy(), z[f"valid{i}"].copy()


def cache_path(fold):
    return CACHE / f"{CACHE_TAG}__{FRESH_SEED}__{fold}.npz"


def strip_meta(meta):
    # Preserve selector and representative learning curves while avoiding large
    # prediction arrays in the JSON report.
    inner = meta.get("inner", {})
    return {
        "selected_epochs": int(meta.get("selected_epochs", -1)),
        "actual_epochs": int(meta.get("actual_epochs", -1)),
        "minimum_epochs": int(meta.get("minimum_inner_training_epochs", -1)),
        "best_inner_stop_normalized_mae": float(meta.get("best_inner_stop_normalized_mae", float("nan"))),
        "train_rows": int(meta.get("train_rows", -1)),
        "trainable_parameters": int(meta.get("trainable_parameters", -1)),
        "runtime_seconds": float(meta.get("runtime_seconds", float("nan"))),
        "inner_selected_epochs": int(inner.get("selected_epochs", -1)),
        "inner_actual_epochs": int(inner.get("actual_epochs", -1)),
        "inner_curve": inner.get("curve", []),
        "inner_best_loss": float(inner.get("best_inner_stop_normalized_mae", float("nan"))),
        "fitted_state_sha256": meta.get("fitted_state_sha256"),
        "zero_epoch_selection_allowed": bool(meta.get("zero_epoch_selection_allowed", True)),
    }


def fit_one(fold):
    path = cache_path(fold)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if all(k in z.files for k in ("ratio", "anchor_valid", "selected_epochs", "minimum_epochs")):
                if np.isfinite(z["ratio"]).all() and (z["ratio"] > 0).all() and int(z["selected_epochs"]) >= int(z["minimum_epochs"]) > 0:
                    return fold, True, {"cached": True, "selected_epochs": int(z["selected_epochs"]), "minimum_epochs": int(z["minimum_epochs"])}
    try:
        tr, va = ns["FOLDS"][fold]
        anchor_tr, anchor_va = anchor_arrays(fold)
        y_ratio = np.asarray(ns["Y"][tr], dtype=float).copy()
        y_ratio[:, 1] = np.asarray(ns["Y"][tr, 1], dtype=float) / anchor_tr
        if not np.isfinite(y_ratio).all() or (y_ratio[:, 1] <= 0).any():
            raise ValueError("invalid ratio targets")
        with threadpool_limits(limits=1):
            pred, meta = ns["D"].fit_predict(cfg(), ns["X"][tr], y_ratio, ns["X"][va], seed=FRESH_SEED, feature_names=ns["NAMES"])
        ratio = np.asarray(pred[:, 1], dtype=float)
        selected = int(meta.get("selected_epochs", -1))
        minimum = int(meta.get("minimum_inner_training_epochs", cfg().get("min_epochs", -1)))
        if selected < minimum or selected <= 0:
            raise ValueError(f"illegal selected_epochs={selected} minimum={minimum}")
        if not np.isfinite(ratio).all() or (ratio <= 0).any():
            raise ValueError("invalid ratio predictions")
        train_pred = np.asarray(meta["train_predictions"], dtype=float)[:, 1]
        train_wmape = float(np.abs(y_ratio[:, 1] - train_pred).sum() / np.abs(y_ratio[:, 1]).sum())
        outer_ratio = np.asarray(ns["Y"][va, 1], dtype=float) / anchor_va
        outer_wmape = float(np.abs(outer_ratio - ratio).sum() / np.abs(outer_ratio).sum())
        meta_small = strip_meta(meta)
        np.savez_compressed(path, ratio=ratio, anchor_valid=anchor_va,
                            selected_epochs=np.asarray(selected, dtype=int),
                            actual_epochs=np.asarray(int(meta.get("actual_epochs", -1)), dtype=int),
                            minimum_epochs=np.asarray(minimum, dtype=int),
                            train_wmape=np.asarray(train_wmape, dtype=float),
                            outer_ratio_wmape=np.asarray(outer_wmape, dtype=float),
                            meta_json=np.asarray(json.dumps(meta_small, ensure_ascii=False), dtype="U"),
                            target_sha256=np.asarray(hashlib.sha256(np.ascontiguousarray(y_ratio[:, 1]).tobytes()).hexdigest()))
        return fold, True, {"cached": False, "selected_epochs": selected, "minimum_epochs": minimum, "train_ratio_wmape": train_wmape, "outer_ratio_wmape": outer_wmape, "meta": meta_small}
    except Exception as e:
        return fold, False, f"{type(e).__name__}: {str(e)[:240]}"


def load_fresh(fold):
    with np.load(cache_path(fold), allow_pickle=False) as z:
        ratio = z["ratio"].copy(); anchor = z["anchor_valid"].copy()
        selected = int(z["selected_epochs"]); minimum = int(z["minimum_epochs"])
        train_wmape = float(z["train_wmape"]); outer_wmape = float(z["outer_ratio_wmape"])
        meta_json = str(z["meta_json"].item()) if "meta_json" in z.files else "{}"
    return ratio, anchor, selected, minimum, train_wmape, outer_wmape, json.loads(meta_json)


def cached_rg(seed, fold):
    path = CACHE / f"round21_rg12__{seed}__{fold}.npz"
    with np.load(path, allow_pickle=False) as z:
        pred = np.asarray(z["time"], dtype=float); selected = int(z["selected_epochs"]); minimum = int(z["minimum_epochs"])
    if selected < minimum or selected <= 0 or not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError(f"invalid rg cache {path}")
    return pred, {"path": str(path), "selected_epochs": selected, "minimum_epochs": minimum}



def evaluate(name, fold, y, mdv2, parent_experts, r25_extras, fresh):
    parent = 0.5 * mdv2 + 0.5 * np.mean(parent_experts + [x[0] for x in r25_extras], axis=0)
    candidate = 0.5 * mdv2 + 0.5 * np.mean(parent_experts + [x[0] for x in r25_extras] + [fresh], axis=0)
    ep = np.abs(y - parent); ec = np.abs(y - candidate)
    p_w = float(ep.sum() / np.abs(y).sum()); c_w = float(ec.sum() / np.abs(y).sum())
    return {"fold": fold, "candidate": name,
            "score_delta_vs_r25": float(50.0 * (p_w - c_w)),
            "mae_delta_vs_r25": float(ec.mean() - ep.mean()),
            "parent_time_wmape_r25": p_w, "candidate_time_wmape": c_w,
            "finite": bool(np.isfinite(candidate).all()), "positive": bool((candidate > 0).all()),
            "count": int(len(y)), "extras": [m for _, m in r25_extras], "new_ratio32_seed": FRESH_SEED}


def main():
    say(f"ROUND30C start fresh ratio32 seed={FRESH_SEED} workers={ns['WORKERS']} comparison=LOCAL_R25_PARENT_ONLY")
    jobs = list(FOLDS)
    rows_fit = []; bad = 0
    with ThreadPoolExecutor(max_workers=min(len(jobs), int(ns["WORKERS"]))) as ex:
        for fold, good, detail in ex.map(fit_one, jobs):
            if good:
                rows_fit.append({"fold": fold, **(detail if isinstance(detail, dict) else {"detail": detail})})
                say(f"ROUND30C fit ok {fold} detail={detail}")
            else:
                bad += 1; say(f"ROUND30C FIT-FAIL {fold} detail={detail}")
    if bad:
        raise RuntimeError(f"Round25 fit failures: {bad}")
    rows = []
    fit_by_fold = {}
    for fold in FOLDS:
        ratio, anchor, selected, minimum, train_w, outer_w, meta_small = load_fresh(fold)
        fresh = anchor * ratio
        y = np.asarray(ns["Y"][ns["FOLDS"][fold][1], 1], dtype=float)
        mdv2 = np.asarray(ns["MDV2"][fold], dtype=float)
        parent_experts = [np.asarray(ns["cached_time"]("base", s, fold), dtype=float) for s in BASE_SEEDS]
        rg = [cached_rg(s, fold) for s in RG_SEEDS]
        fresh_meta = {"path": str(cache_path(fold)), "selected_epochs": selected, "minimum_epochs": minimum, "train_ratio_wmape": train_w, "outer_ratio_wmape": outer_w, "seed": FRESH_SEED}
        old_fresh_path = CACHE / ("round25_ratio32__260960__" + fold + ".npz")
        with np.load(old_fresh_path, allow_pickle=False) as zold:
            old_ratio = np.asarray(zold["ratio"], dtype=float); old_anchor = np.asarray(zold["anchor_valid"], dtype=float)
            old_sel = int(zold["selected_epochs"]); old_min = int(zold["minimum_epochs"])
        if old_sel < old_min or old_sel <= 0 or not np.isfinite(old_ratio).all() or (old_ratio <= 0).any():
            raise ValueError(f"invalid R25 ratio32 cache {old_fresh_path}")
        old_fresh = old_anchor * old_ratio
        old_meta = {"path": str(old_fresh_path), "selected_epochs": old_sel, "minimum_epochs": old_min, "seed": 260960}
        rows.append(evaluate("r25_plus_fresh_ratio32_260969", fold, y, mdv2, parent_experts, rg + [(old_fresh, old_meta)], fresh))
        fit_by_fold[fold] = {"selected_epochs": selected, "minimum_epochs": minimum, "train_ratio_wmape": train_w, "outer_ratio_wmape": outer_w, "curve": meta_small.get("inner_curve", []), "meta": meta_small}
        say(f"ROUND30C {fold} r25_plus_fresh_ratio32_260969 score_delta_vs_r25={rows[-1]['score_delta_vs_r25']:+.9f}")
    summary = {}
    for name in sorted({r["candidate"] for r in rows}):
        rr = [r for r in rows if r["candidate"] == name]; ds = [r["score_delta_vs_r25"] for r in rr]
        summary[name] = {"fold_deltas": ds, "mean": float(np.mean(ds)), "worst_fold": float(min(ds)), "all_fold_positive": bool(all(x > 0 for x in ds)), "valid": bool(all(r["finite"] and r["positive"] for r in rr))}
    result = {"round": "30C", "proposal": str(ROOT / "ROUND30C_PROPOSAL.json"), "rows": rows, "fit": fit_by_fold, "summary": summary,
              "distribution_patch_sha256": PATCH_SHA256,
              "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen R25; no official score/test labels.",
              "no_test_labels_for_fitting": True, "no_zip": True, "no_official_score": True, "no_rl": True,
              "fixed_weights_before_scoring": True, "parent_formula": "0.5*MDV2 + 0.5*mean(6 base + rg12 seeds 260957/260958 + ratio32 seed 260960)", "candidate_formula": "0.5*MDV2 + 0.5*mean(6 base + rg12 seeds 260957/260958 + ratio32 seeds 260960/260969)"}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    say("ROUND30C done; no candidate ZIP created")


if __name__ == "__main__":
    main()





