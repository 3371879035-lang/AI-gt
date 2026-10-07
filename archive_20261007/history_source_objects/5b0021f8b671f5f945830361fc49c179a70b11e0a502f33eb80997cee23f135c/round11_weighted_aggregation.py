"""Round11: fixed fold-local nonnegative/shrunk aggregation of T2's six base Time experts.

This is a bounded local experiment only.  It never reads test labels or official scores,
and it creates no ZIP.  For each held-out development fold, weights are fit on the other
two folds and then applied once to the holdout.  The MDV2 component of T2 is unchanged.
"""
from pathlib import Path
import json, math, time
import numpy as np
from scipy.optimize import minimize

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
text = SRC.read_text(encoding="utf-8")
head = text.split("T0 = time.time()")[0]
ns = {"__name__": "round11_weighted_aggregation"}
exec(compile(head, str(SRC), "exec"), ns)

ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
OUT = ROOT / "round11_weighted_aggregation.json"
folds = ("dev0", "dev1", "dev2")
parent = [("base", s) for s in (260927, 260928, 260931, 260932, 260933, 260934)]
uniform = np.full(len(parent), 1.0 / len(parent), dtype=float)
LAMBDA_FRACTION = 0.30
SHRINK_TO_UNIFORM = 0.35

# Confirm the six frozen parent experts are available.  This call is a no-op when the
# sealed cache is intact, and may only reproduce a missing local parent cache entry.
ok, bad = ns["ensure_pool"](["base"], [260927, 260928, 260931, 260932, 260933, 260934], folds=folds)
ns["say"]("ROUND11 parent cache check ok=%d bad=%d" % (ok, bad))
if bad:
    raise RuntimeError("parent cache check failed")


def arrays_for(fold):
    experts = np.stack([ns["cached_time"](tag, seed, fold) for tag, seed in parent], axis=1)
    mdv2 = np.asarray(ns["MDV2"][fold], dtype=float)
    y = np.asarray(ns["Y"][ns["FOLDS"][fold][1]][:, 1], dtype=float)
    if experts.shape[0] != y.shape[0] or mdv2.shape != y.shape:
        raise ValueError((fold, experts.shape, mdv2.shape, y.shape))
    return experts, mdv2, y


def full_pred(experts, mdv2, weights):
    # T2 ProductTime recipe: MDV2 and the expert mean each carry 50 percent.
    return 0.5 * mdv2 + 0.5 * (experts @ weights)


def metrics(y, pred):
    err = np.abs(y - pred)
    return {
        "mae": float(err.mean()),
        "wmape": float(err.sum() / np.abs(y).sum()),
        "min_prediction": float(np.min(pred)),
        "max_prediction": float(np.max(pred)),
        "finite": bool(np.isfinite(pred).all()),
        "positive": bool((pred > 0).all()),
        "count": int(pred.size),
    }


def fit_weights(train_folds):
    blocks = [arrays_for(f) for f in train_folds]
    A = np.concatenate([b[0] for b in blocks], axis=0)
    M = np.concatenate([b[1] for b in blocks], axis=0)
    y = np.concatenate([b[2] for b in blocks], axis=0)
    parent_pred = full_pred(A, M, uniform)
    den = float(np.abs(y).sum())
    parent_wmape = float(np.abs(y - parent_pred).sum() / den)
    # Fixed before reading holdout results: mild quadratic pressure toward equal experts.
    lam = LAMBDA_FRACTION * parent_wmape

    def objective(w):
        pred = full_pred(A, M, w)
        wmape = np.abs(y - pred).sum() / den
        penalty = lam * np.sum((w - uniform) ** 2)
        return float(wmape + penalty)

    result = minimize(
        objective,
        uniform.copy(),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(parent),
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"maxiter": 1000, "ftol": 1e-12, "disp": False},
    )
    if not result.success:
        raise RuntimeError("weight optimizer failed: %s" % result.message)
    raw = np.asarray(result.x, dtype=float)
    raw = np.clip(raw, 0.0, None); raw /= raw.sum()
    shrunk = (1.0 - SHRINK_TO_UNIFORM) * raw + SHRINK_TO_UNIFORM * uniform
    shrunk = np.clip(shrunk, 0.0, None); shrunk /= shrunk.sum()
    return {
        "train_folds": list(train_folds),
        "train_sample_count": int(y.size),
        "train_parent_wmape": parent_wmape,
        "lambda_fraction": LAMBDA_FRACTION,
        "lambda_absolute": float(lam),
        "shrink_to_uniform": SHRINK_TO_UNIFORM,
        "optimizer": "SLSQP_nonnegative_simplex",
        "raw_weights": raw.tolist(),
        "shrunk_weights": shrunk.tolist(),
        "raw_objective": float(objective(raw)),
        "shrunk_objective_on_train": float(objective(shrunk)),
    }


rows = []
for hold in folds:
    train_folds = tuple(f for f in folds if f != hold)
    fit = fit_weights(train_folds)
    A, M, y = arrays_for(hold)
    parent_pred = full_pred(A, M, uniform)
    candidate_pred = full_pred(A, M, np.asarray(fit["shrunk_weights"], dtype=float))
    parent_m = metrics(y, parent_pred)
    candidate_m = metrics(y, candidate_pred)
    row = {
        "holdout": hold,
        "fit": fit,
        "parent_equal_mean": parent_m,
        "weighted_shrunk": candidate_m,
        "mae_delta_candidate_minus_parent": float(candidate_m["mae"] - parent_m["mae"]),
        "wmape_delta_candidate_minus_parent": float(candidate_m["wmape"] - parent_m["wmape"]),
        "local_time_score_delta_vs_parent": float(50.0 * (parent_m["wmape"] - candidate_m["wmape"])),
        "all_values_valid": bool(candidate_m["finite"] and candidate_m["positive"]),
    }
    rows.append(row)
    ns["say"](
        "ROUND11 %s score_delta=%+.9f mae_delta=%+.9f wmape_delta=%+.9g weights=%s"
        % (
            hold,
            row["local_time_score_delta_vs_parent"],
            row["mae_delta_candidate_minus_parent"],
            row["wmape_delta_candidate_minus_parent"],
            ["%.6f" % x for x in fit["shrunk_weights"]],
        )
    )

summary = {
    "all_fold_positive_local_time_score_delta": bool(all(r["local_time_score_delta_vs_parent"] > 0 for r in rows)),
    "mean_local_time_score_delta": float(np.mean([r["local_time_score_delta_vs_parent"] for r in rows])),
    "fold_local_time_score_deltas": [r["local_time_score_delta_vs_parent"] for r in rows],
    "candidate_promotable": False,
    "reason": "Round11 has no ZIP; promotion would require positive exact local delta on all three folds and a separate confirmation.",
}
result = {
    "round": 11,
    "proposal": str(ROOT / "ROUND11_PROPOSAL.json"),
    "comparison_boundary": "LOCAL ONLY: exact held-out development-fold T2 base6 deltas; no official score and no upload.",
    "parent": [list(x) for x in parent],
    "recipe": {
        "aggregation": "0.5*MDV2 + 0.5*weighted six-base-expert Time",
        "fit_loss": "training-fold Time WMAPE + lambda*||w-uniform||_2^2",
        "nonnegative_simplex": True,
        "lambda_fraction_of_train_parent_wmape": LAMBDA_FRACTION,
        "fixed_shrink_to_uniform": SHRINK_TO_UNIFORM,
    },
    "rows": rows,
    "summary": summary,
    "no_zip": True,
    "no_test_labels": True,
    "no_official_score": True,
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
ns["say"](
    "ROUND11 done all_fold_positive=%s mean_score_delta=%+.9f no ZIP"
    % (summary["all_fold_positive_local_time_score_delta"], summary["mean_local_time_score_delta"])
)
