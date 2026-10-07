"""Round32: new robust row-wise aggregation representation for the frozen T2 parent.

This is a local-only structural probe. It never reads test labels or official scores and
does not create a submission ZIP. The parent remains 0.5*MDV2 + 0.5*mean(six experts).
The only edit is the row-wise center used for the six expert Time predictions.
"""
from pathlib import Path
import json, math
import numpy as np

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
HEAD = SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns = {"__name__": "round32_t2_robust_aggregation"}
exec(compile(HEAD, str(SRC), "exec"), ns)

ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
OUT = ROOT / "round32_t2_robust_aggregation.json"
FOLDS = ("dev0", "dev1", "dev2")
PARENT = [("base", s) for s in (260927, 260928, 260931, 260932, 260933, 260934)]
VARIANTS = ("trimmed_mean_1", "row_median", "mad_winsorized")
MAD_SCALE = 1.5


def arrays_for(fold):
    experts = np.stack([ns["cached_time"](tag, seed, fold) for tag, seed in PARENT], axis=1)
    mdv2 = np.asarray(ns["MDV2"][fold], dtype=float)
    y = np.asarray(ns["Y"][ns["FOLDS"][fold][1]][:, 1], dtype=float)
    if experts.shape != (y.size, 6) or mdv2.shape != y.shape:
        raise ValueError((fold, experts.shape, mdv2.shape, y.shape))
    return experts, mdv2, y


def center(experts, variant):
    if variant == "trimmed_mean_1":
        s = np.sort(experts, axis=1)
        return np.mean(s[:, 1:-1], axis=1)
    if variant == "row_median":
        return np.median(experts, axis=1)
    if variant == "mad_winsorized":
        med = np.median(experts, axis=1)
        mad = np.median(np.abs(experts - med[:, None]), axis=1)
        lo = med - MAD_SCALE * mad
        hi = med + MAD_SCALE * mad
        return np.mean(np.clip(experts, lo[:, None], hi[:, None]), axis=1)
    raise KeyError(variant)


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
for fold in FOLDS:
    experts, mdv2, y = arrays_for(fold)
    parent = 0.5 * mdv2 + 0.5 * np.mean(experts, axis=1)
    pm = metrics(y, parent)
    row = {"fold": fold, "parent": pm, "variants": []}
    for variant in VARIANTS:
        pred = 0.5 * mdv2 + 0.5 * center(experts, variant)
        cm = metrics(y, pred)
        score_delta = 50.0 * (pm["wmape"] - cm["wmape"])
        result = {
            "variant": variant,
            "candidate": cm,
            "score_delta_time_vs_t2": float(score_delta),
            "score_delta_total_vs_t2": float(score_delta),
            "mae_delta_candidate_minus_parent": float(cm["mae"] - pm["mae"]),
            "train_to_outer_gap": None,
            "train_to_outer_gap_status": "not_applicable_deterministic_aggregation",
            "all_values_valid": bool(cm["finite"] and cm["positive"]),
        }
        row["variants"].append(result)
        ns["say"](
            "ROUND32 %s %s score_delta=%+.9f mae_delta=%+.9f finite=%s positive=%s"
            % (fold, variant, score_delta, result["mae_delta_candidate_minus_parent"], cm["finite"], cm["positive"])
        )
    rows.append(row)

summaries = []
for variant in VARIANTS:
    rr = [next(x for x in row["variants"] if x["variant"] == variant) for row in rows]
    ds = [float(x["score_delta_time_vs_t2"]) for x in rr]
    summaries.append({
        "variant": variant,
        "fold_deltas": ds,
        "mean_delta": float(np.mean(ds)),
        "worst_fold_delta": float(min(ds)),
        "all_fold_positive": bool(all(x > 0 for x in ds)),
        "valid": bool(all(x["all_values_valid"] for x in rr)),
        "train_to_outer_gap_status": "not_applicable_deterministic_aggregation",
        "candidate_promotable": False,
    })

result = {
    "round": "32",
    "proposal": str(ROOT / "ROUND32_PROPOSAL.json"),
    "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time and total deltas versus frozen T2 six-expert ProductTime parent. Iron is inherited exactly. No test labels, official score, RL, ZIP or upload.",
    "parent": [list(x) for x in PARENT],
    "rowwise_variants": {"trimmed_mean_1": "drop min/max", "row_median": "median", "mad_winsorized": "clip at median +/- 1.5*MAD"},
    "rows": rows,
    "summaries": summaries,
    "no_test_labels_for_fitting": True,
    "no_rl": True,
    "no_zip": True,
    "no_official_score": True,
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
ns["say"]("ROUND32 done; no candidate ZIP created")
