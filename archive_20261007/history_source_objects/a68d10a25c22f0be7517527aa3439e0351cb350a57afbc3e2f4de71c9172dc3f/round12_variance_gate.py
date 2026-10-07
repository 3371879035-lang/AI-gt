"""Round12: fixed, fold-local variance gate probe for the frozen T2 six-expert Time parent.

The parent recipe is untouched.  For each holdout development fold, expert disagreement
is normalized with the other two folds only, then a pre-registered low-capacity gate
shrinks the expert-mean residual toward MDV2.  Every fixed shrink constant is scored;
none is selected from a holdout result.  This file never creates a ZIP or reads test labels.
"""
from pathlib import Path
import json, math
import numpy as np

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
src_text = SRC.read_text(encoding="utf-8")
head = src_text.split("T0 = time.time()")[0]
ns = {"__name__": "round12_variance_gate"}
exec(compile(head, str(SRC), "exec"), ns)

ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
OUT = ROOT / "round12_variance_gate.json"
FOLDS = ("dev0", "dev1", "dev2")
PARENT = [("base", s) for s in (260927, 260928, 260931, 260932, 260933, 260934)]
K_VALUES = (0.05, 0.10, 0.20)
GMAX = 0.25
ZSCALE = 1.4826
EPS = 1e-9

ok, bad = ns["ensure_pool"](["base"], [s for _, s in PARENT], folds=FOLDS)
ns["say"]("ROUND12 parent cache check ok=%d bad=%d" % (ok, bad))
if bad:
    raise RuntimeError("parent cache check failed")


def arrays_for(fold):
    experts = np.stack([ns["cached_time"](tag, seed, fold) for tag, seed in PARENT], axis=1)
    mdv2 = np.asarray(ns["MDV2"][fold], dtype=float)
    y = np.asarray(ns["Y"][ns["FOLDS"][fold][1]][:, 1], dtype=float)
    if experts.shape != (y.size, len(PARENT)) or mdv2.shape != y.shape:
        raise ValueError((fold, experts.shape, mdv2.shape, y.shape))
    return experts, mdv2, y


def robust_center_scale(s_blocks):
    all_s = np.concatenate(s_blocks).astype(float)
    center = float(np.median(all_s))
    mad = float(np.median(np.abs(all_s - center)))
    scale = float(ZSCALE * mad)
    return center, scale


def candidate_pred(experts, mdv2, center, scale, k):
    mean = np.mean(experts, axis=1)
    dispersion = np.std(experts, axis=1, ddof=1)
    denom = max(scale, EPS)
    z = np.clip((dispersion - center) / denom, 0.0, 3.0)
    gate = np.clip(k * z, 0.0, GMAX)
    # Parent = MDV2 + 0.5*(expert_mean - MDV2); only the residual is gated.
    pred = mdv2 + 0.5 * (1.0 - gate) * (mean - mdv2)
    return pred, dispersion, z, gate


def metrics(y, pred):
    err = np.abs(y - pred)
    return {
        "mae": float(err.mean()),
        "wmape": float(err.sum() / np.abs(y).sum()),
        "finite": bool(np.isfinite(pred).all()),
        "positive": bool((pred > 0).all()),
        "count": int(pred.size),
        "min_prediction": float(np.min(pred)),
        "max_prediction": float(np.max(pred)),
    }


rows = []
for hold in FOLDS:
    train_folds = tuple(f for f in FOLDS if f != hold)
    train_arrays = [arrays_for(f)[0] for f in train_folds]
    train_disp = [np.std(a, axis=1, ddof=1) for a in train_arrays]
    center, scale = robust_center_scale(train_disp)
    experts, mdv2, y = arrays_for(hold)
    mean = np.mean(experts, axis=1)
    parent_pred = mdv2 + 0.5 * (mean - mdv2)
    parent_m = metrics(y, parent_pred)
    hold_row = {
        "holdout": hold,
        "train_folds": list(train_folds),
        "dispersion_train_median": center,
        "dispersion_train_robust_scale": scale,
        "parent_equal_mean": parent_m,
        "candidates": [],
    }
    for k in K_VALUES:
        pred, dispersion, z, gate = candidate_pred(experts, mdv2, center, scale, k)
        cm = metrics(y, pred)
        row = {
            "k": k,
            "gmax": GMAX,
            "candidate": cm,
            "mae_delta_candidate_minus_parent": float(cm["mae"] - parent_m["mae"]),
            "wmape_delta_candidate_minus_parent": float(cm["wmape"] - parent_m["wmape"]),
            "local_time_score_delta_vs_parent": float(50.0 * (parent_m["wmape"] - cm["wmape"])),
            "gate_fraction_nonzero": float(np.mean(gate > 0.0)),
            "gate_mean": float(np.mean(gate)),
            "gate_max": float(np.max(gate)),
            "z_mean": float(np.mean(z)),
            "z_max": float(np.max(z)),
            "all_values_valid": bool(cm["finite"] and cm["positive"]),
        }
        hold_row["candidates"].append(row)
        ns["say"](
            "ROUND12 %s k=%.2f score_delta=%+.9f mae_delta=%+.9f wmape_delta=%+.9g gate_mean=%.6f"
            % (hold, k, row["local_time_score_delta_vs_parent"], row["mae_delta_candidate_minus_parent"], row["wmape_delta_candidate_minus_parent"], row["gate_mean"])
        )
    rows.append(hold_row)

summaries = []
for k in K_VALUES:
    selected = [next(c for c in r["candidates"] if c["k"] == k) for r in rows]
    deltas = [float(c["local_time_score_delta_vs_parent"]) for c in selected]
    summaries.append({
        "k": k,
        "fold_local_time_score_deltas": deltas,
        "mean_local_time_score_delta": float(np.mean(deltas)),
        "all_fold_positive": bool(all(d > 0 for d in deltas)),
        "candidate_promotable": False,
    })

best_mean = max(summaries, key=lambda x: x["mean_local_time_score_delta"])
result = {
    "round": 12,
    "proposal": str(ROOT / "ROUND12_PROPOSAL.json"),
    "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE score deltas versus frozen T2 base6; no official score and no upload.",
    "parent": [list(x) for x in PARENT],
    "recipe": {
        "parent_prediction": "MDV2 + 0.5*(mean(six_base_experts)-MDV2)",
        "dispersion": "sample standard deviation across six frozen base experts",
        "normalization": "median and 1.4826*MAD of dispersion on the two non-held-out folds",
        "z_clip": [0.0, 3.0],
        "gate": "clip(k*z, 0, 0.25); shrink only expert residual toward MDV2",
        "k_values_pre_registered": list(K_VALUES),
    },
    "rows": rows,
    "summaries": summaries,
    "best_by_mean_is_not_promoted": best_mean,
    "no_zip": True,
    "no_test_labels": True,
    "no_official_score": True,
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
ns["say"](
    "ROUND12 done; best_mean_k=%.2f mean_score_delta=%+.9f all_fold_positive=%s; no ZIP"
    % (best_mean["k"], best_mean["mean_local_time_score_delta"], best_mean["all_fold_positive"])
)
