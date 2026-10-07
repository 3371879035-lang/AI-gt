"""Round27: bounded log/relative residual calibration of frozen R25 parent.

All calibrator variants are pre-registered before scoring. For each held-out
fold, fit a single robust residual center on the other two local development
folds and apply a fixed shrinkage plus +/-2% multiplicative bound. The parent
is the fixed Round25 portfolio; no held-out/test labels enter fitting, and no
post-hoc weight selection, RL, ZIP, or upload is performed.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, json, math
import numpy as np

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE = ROOT / "pool"
head = SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns = {"__name__": "round27_bounded_log_relative"}
exec(compile(head, str(SRC), "exec"), ns)

FOLDS = ("dev0", "dev1", "dev2")
BASE_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)
RG_SEEDS = (260957, 260958)
RATIO_SEED = 260960
RATIO_TAG = "round25"
EPS = 1e-8
CLIP = 0.02
OUT = ROOT / "round27_bounded_log_relative.json"
LOG = ROOT / "round27_stdout.log"

CALIBRATORS = (
    "raw_r25",
    "log_residual_median_shrink025_clip002",
    "log_residual_median_shrink050_clip002",
    "relative_residual_median_shrink025_clip002",
    "relative_residual_mean_shrink025_clip002",
)


def say(msg: str):
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def load_cache(path: Path, key: str):
    with np.load(path, allow_pickle=False) as z:
        arr = np.asarray(z[key], dtype=float).copy()
        selected = int(z["selected_epochs"]) if "selected_epochs" in z.files else -1
        minimum = int(z["minimum_epochs"]) if "minimum_epochs" in z.files else -1
    if selected > 0 and minimum > 0 and selected < minimum:
        raise ValueError(f"illegal selector {path}: {selected} < {minimum}")
    if not np.isfinite(arr).all() or (arr <= 0).any():
        raise ValueError(f"non-finite/non-positive cache {path}")
    return arr, {"path": str(path), "selected_epochs": selected, "minimum_epochs": minimum}


def parent_pred(fold: str):
    mdv2 = np.asarray(ns["MDV2"][fold], dtype=float)
    members = [np.asarray(ns["cached_time"]("base", seed, fold), dtype=float) for seed in BASE_SEEDS]
    meta = []
    for seed in RG_SEEDS:
        arr, m = load_cache(CACHE / f"round21_rg12__{seed}__{fold}.npz", "time")
        members.append(arr); meta.append(m)
    ratio_path = CACHE / f"{RATIO_TAG}_ratio32__{RATIO_SEED}__{fold}.npz"
    with np.load(ratio_path, allow_pickle=False) as z:
        ratio = np.asarray(z["ratio"], dtype=float)
        anchor = np.asarray(z["anchor_valid"], dtype=float)
        selected = int(z["selected_epochs"]); minimum = int(z["minimum_epochs"])
        ratio_train_wmape = float(z["train_wmape"])
        ratio_outer_wmape = float(z["outer_ratio_wmape"])
    if selected < minimum or selected <= 0:
        raise ValueError(f"illegal ratio selector {ratio_path}: {selected} < {minimum}")
    rat = ratio * anchor
    if not np.isfinite(rat).all() or (rat <= 0).any():
        raise ValueError(f"non-finite/non-positive ratio prediction {ratio_path}")
    members.append(rat)
    meta.append({"path": str(ratio_path), "selected_epochs": selected, "minimum_epochs": minimum,
                 "train_ratio_wmape": ratio_train_wmape, "outer_ratio_wmape": ratio_outer_wmape})
    pred = 0.5 * mdv2 + 0.5 * np.mean(members, axis=0)
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError(f"invalid R25 parent prediction {fold}")
    return pred, {"formula": "0.5*MDV2 + 0.5*mean(6 base + rg12[260957,260958] + ratio32[260960])", "extras": meta}


def target(fold: str):
    y = np.asarray(ns["Y"][ns["FOLDS"][fold][1], 1], dtype=float)
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError(f"invalid target {fold}")
    return y


def fit_params(kind: str, p: np.ndarray, y: np.ndarray):
    if kind == "raw_r25":
        return {"kind": kind, "center": 0.0, "scale": 1.0}
    log_res = np.log(np.maximum(y, EPS)) - np.log(np.maximum(p, EPS))
    if kind.startswith("log_residual"):
        center = float(np.median(log_res))
        shrink = 0.25 if "shrink025" in kind else 0.50
        delta = float(np.clip(shrink * center, -CLIP, CLIP))
        return {"kind": kind, "center": center, "shrink": shrink, "delta": delta, "scale": math.exp(delta)}
    ratios = y / p
    center = float(np.median(ratios) if "median" in kind else np.mean(ratios))
    delta = float(np.clip(0.25 * (center - 1.0), -CLIP, CLIP))
    return {"kind": kind, "center": center, "shrink": 0.25, "delta": delta, "scale": 1.0 + delta}


def apply_params(kind: str, p: np.ndarray, pars: dict):
    p = np.asarray(p, dtype=float)
    out = p * float(pars.get("scale", 1.0))
    if not np.isfinite(out).all() or (out <= 0).any():
        raise ValueError(f"invalid calibrated output {kind}")
    return out


def metrics(y, pred, parent_pred_arr):
    base_w = float(np.abs(y - parent_pred_arr).sum() / np.abs(y).sum())
    cal_w = float(np.abs(y - pred).sum() / np.abs(y).sum())
    return {"base_wmape": base_w, "calibrated_wmape": cal_w,
            "score_delta_vs_r25": float(50.0 * (base_w - cal_w)),
            "mae_delta_vs_r25": float(np.mean(np.abs(y - pred)) - np.mean(np.abs(y - parent_pred_arr))),
            "finite": bool(np.isfinite(pred).all()), "positive": bool((pred > 0).all())}


def main():
    LOG.write_text("", encoding="utf-8")
    say(f"ROUND27 start parent=R25 ratio_seed={RATIO_SEED} calibrators={CALIBRATORS} comparison=LOCAL_R25_ONLY")
    parent = {}; targets = {}; meta = {}
    for fold in FOLDS:
        parent[fold], meta[fold] = parent_pred(fold)
        targets[fold] = target(fold)
        say(f"ROUND27 parent {fold} count={len(parent[fold])} finite={np.isfinite(parent[fold]).all()} positive={(parent[fold] > 0).all()}")
    rows = []
    for hold in FOLDS:
        train_folds = [f for f in FOLDS if f != hold]
        p_train = np.concatenate([parent[f] for f in train_folds])
        y_train = np.concatenate([targets[f] for f in train_folds])
        p_hold = parent[hold]; y_hold = targets[hold]
        for kind in CALIBRATORS:
            pars = fit_params(kind, p_train, y_train)
            train_cal = apply_params(kind, p_train, pars)
            hold_cal = apply_params(kind, p_hold, pars)
            base_train_w = float(np.abs(y_train - p_train).sum() / np.abs(y_train).sum())
            train_w = float(np.abs(y_train - train_cal).sum() / np.abs(y_train).sum())
            base_hold = metrics(y_hold, hold_cal, p_hold)
            rows.append({
                "holdout": hold, "train_folds": train_folds, "calibrator": kind,
                "fit_parameters": pars, "epochs": 0,
                "train_parent_wmape": base_train_w, "train_calibrated_wmape": train_w,
                "train_to_outer_gap": float(base_hold["calibrated_wmape"] - train_w),
                **base_hold,
                "prediction_min": float(np.min(hold_cal)), "prediction_max": float(np.max(hold_cal)),
                "fit_sample_count": int(len(y_train)), "holdout_sample_count": int(len(y_hold)),
                "parent_meta": meta[hold],
            })
            say(f"ROUND27 {hold} {kind} delta_vs_r25={base_hold['score_delta_vs_r25']:+.9f} train_gap={rows[-1]['train_to_outer_gap']:+.9f}")
    summary = {}
    for kind in CALIBRATORS:
        rr = [r for r in rows if r["calibrator"] == kind]
        ds = [r["score_delta_vs_r25"] for r in rr]
        summary[kind] = {"fold_deltas": ds, "mean": float(np.mean(ds)), "worst_fold": float(min(ds)),
                         "all_fold_positive": bool(all(x > 0 for x in ds)),
                         "valid": bool(all(r["finite"] and r["positive"] for r in rr)),
                         "train_to_outer_gaps": [r["train_to_outer_gap"] for r in rr]}
    result = {"round": 27, "proposal": str(ROOT / "ROUND27_PROPOSAL.json"), "rows": rows, "summary": summary,
              "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen R25; no official score/test labels.",
              "parent_formula": "0.5*MDV2 + 0.5*mean(6 base experts + rg12 seeds260957,260958 + ratio32 seed260960)",
              "no_test_labels_for_fitting": True, "no_official_score": True, "no_zip": True, "no_rl": True,
              "fixed_calibrators_before_scoring": True, "epochs": 0}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    say("ROUND27 done; no candidate ZIP created")


if __name__ == "__main__":
    main()


