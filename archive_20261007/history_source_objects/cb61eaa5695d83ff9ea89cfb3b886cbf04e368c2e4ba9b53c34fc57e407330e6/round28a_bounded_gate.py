"""Round28-A: sample-level bounded mixture-of-experts gate.

The fixed parent is R25. The alternative is the previously evaluated dual-ratio
portfolio (adds the independent ratio32 seed 260959 to R25). For each held-out
development fold, a low-capacity closed-form gate is fit only on the other two
folds using expert disagreement normalized by the fold-local Anchor. The gate is
clipped to [0,1] and mixed with R25. Two pre-registered feature forms/seeds are
run; no post-hoc weighting, test labels, official score, RL, ZIP, or upload.
"""
from __future__ import annotations
from pathlib import Path
import json, math
import numpy as np

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE = ROOT / "pool"
head = SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns = {"__name__": "round28a_bounded_gate"}
exec(compile(head, str(SRC), "exec"), ns)

FOLDS = ("dev0", "dev1", "dev2")
BASE_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)
RG_SEEDS = (260957, 260958)
RATIO_R25 = ("round25", 260960)
RATIO_EXTRA = ("round24", 260959)
EPS = 1e-8
OUT = ROOT / "round28a_bounded_gate.json"
LOG = ROOT / "round28a_stdout.log"
CONFIGS = (
    {"name": "signed_ridge_gate", "seed": 260963, "mode": "signed", "ridge": 2.0},
    {"name": "magnitude_ridge_gate", "seed": 260964, "mode": "magnitude", "ridge": 2.0},
)


def say(msg: str):
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def load_time_cache(path: Path, key="time"):
    with np.load(path, allow_pickle=False) as z:
        arr = np.asarray(z[key], dtype=float).copy()
        selected = int(z["selected_epochs"]) if "selected_epochs" in z.files else -1
        minimum = int(z["minimum_epochs"]) if "minimum_epochs" in z.files else -1
    if selected > 0 and minimum > 0 and selected < minimum:
        raise ValueError(f"illegal selector {path}: {selected} < {minimum}")
    if not np.isfinite(arr).all() or (arr <= 0).any():
        raise ValueError(f"invalid time cache {path}")
    return arr, {"path": str(path), "selected_epochs": selected, "minimum_epochs": minimum}


def load_ratio(tag, seed, fold):
    path = CACHE / f"{tag}_ratio32__{seed}__{fold}.npz"
    with np.load(path, allow_pickle=False) as z:
        ratio = np.asarray(z["ratio"], dtype=float)
        anchor = np.asarray(z["anchor_valid"], dtype=float)
        selected = int(z["selected_epochs"]); minimum = int(z["minimum_epochs"])
        train_w = float(z["train_wmape"]); outer_w = float(z["outer_ratio_wmape"])
    if selected < minimum or selected <= 0:
        raise ValueError(f"illegal ratio selector {path}: {selected} < {minimum}")
    pred = ratio * anchor
    if not np.isfinite(pred).all() or (pred <= 0).any() or not np.isfinite(anchor).all() or (anchor <= 0).any():
        raise ValueError(f"invalid ratio cache {path}")
    return pred, {"path": str(path), "selected_epochs": selected, "minimum_epochs": minimum,
                  "train_ratio_wmape": train_w, "outer_ratio_wmape": outer_w}


def parent_and_dual(fold):
    mdv2 = np.asarray(ns["MDV2"][fold], dtype=float)
    base = []
    meta = []
    for seed in BASE_SEEDS:
        arr = np.asarray(ns["cached_time"]("base", seed, fold), dtype=float)
        if not np.isfinite(arr).all() or (arr <= 0).any():
            raise ValueError(f"invalid base cache {seed} {fold}")
        base.append(arr)
    for seed in RG_SEEDS:
        arr, m = load_time_cache(CACHE / f"round21_rg12__{seed}__{fold}.npz")
        base.append(arr); meta.append(m)
    r25, m25 = load_ratio(*RATIO_R25, fold)
    r24, m24 = load_ratio(*RATIO_EXTRA, fold)
    r25_parent = 0.5 * mdv2 + 0.5 * np.mean(base + [r25], axis=0)
    dual = 0.5 * mdv2 + 0.5 * np.mean(base + [r24, r25], axis=0)
    if not np.isfinite(r25_parent).all() or not np.isfinite(dual).all() or (r25_parent <= 0).any() or (dual <= 0).any():
        raise ValueError(f"invalid parent/dual {fold}")
    # R25 ratio anchor is the only normalization signal; it is legal and fold-local.
    with np.load(CACHE / f"{RATIO_R25[0]}_ratio32__{RATIO_R25[1]}__{fold}.npz", allow_pickle=False) as z:
        anchor = np.asarray(z["anchor_valid"], dtype=float).copy()
    return r25_parent, dual, anchor, {"r25_ratio": m25, "extra_ratio": m24, "rg": meta}


def target(fold):
    y = np.asarray(ns["Y"][ns["FOLDS"][fold][1], 1], dtype=float)
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError(f"invalid target {fold}")
    return y


def feature_vector(mode, p, d, anchor, scale=None):
    z = (d - p) / np.maximum(anchor, EPS)
    if mode == "magnitude":
        z = np.abs(z)
    if scale is None:
        scale = float(np.median(np.abs(z))) + EPS
    z = np.clip(z / scale, -3.0, 3.0)
    return z, scale


def fit_gate(mode, ridge, p, d, y, anchor):
    # Target is the bounded fraction of the expert disagreement that would move p toward y.
    delta = d - p
    z, scale = feature_vector(mode, p, d, anchor)
    mask = np.isfinite(delta) & np.isfinite(z) & (np.abs(delta) > (1e-6 * np.maximum(np.abs(p), 1.0)))
    if int(mask.sum()) < 20:
        return {"mode": mode, "ridge": ridge, "intercept": 0.0, "slope": 0.0, "scale": scale, "fit_rows": int(mask.sum())}
    t = np.clip((y[mask] - p[mask]) / delta[mask], 0.0, 1.0)
    # Weight by disagreement magnitude, capped to prevent a few tiny/huge deltas dominating.
    w = np.clip(np.abs(delta[mask]) / (np.median(np.abs(delta[mask])) + EPS), 0.25, 4.0)
    A = np.column_stack([np.ones(int(mask.sum())), z[mask]])
    W = w[:, None]
    H = A.T @ (W * A)
    H[1, 1] += float(ridge)
    rhs = A.T @ (w * t)
    try:
        coef = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        coef = np.array([float(np.average(t, weights=w)), 0.0])
    return {"mode": mode, "ridge": ridge, "intercept": float(np.clip(coef[0], -1.0, 2.0)),
            "slope": float(np.clip(coef[1], -2.0, 2.0)), "scale": scale, "fit_rows": int(mask.sum())}


def apply_gate(pars, p, d, anchor):
    z, _ = feature_vector(pars["mode"], p, d, anchor, scale=float(pars["scale"]))
    g = np.clip(pars["intercept"] + pars["slope"] * z, 0.0, 1.0)
    out = p + g * (d - p)
    if not np.isfinite(g).all() or np.any(g < 0.0) or np.any(g > 1.0):
        raise ValueError("gate outside [0,1]")
    if not np.isfinite(out).all() or (out <= 0).any():
        raise ValueError("candidate non-finite/non-positive")
    return out, g


def wmape(y, p):
    return float(np.abs(y - p).sum() / np.abs(y).sum())


def main():
    LOG.write_text("", encoding="utf-8")
    say("ROUND28A start parent=R25 alternative=dual_ratio32 configs=%s comparison=LOCAL_R25_ONLY" % ([c["name"] for c in CONFIGS],))
    data = {}
    for f in FOLDS:
        p, d, anchor, meta = parent_and_dual(f)
        y = target(f)
        data[f] = {"parent": p, "dual": d, "anchor": anchor, "y": y, "meta": meta}
        say(f"ROUND28A data {f} count={len(y)} finite={np.isfinite(p).all() and np.isfinite(d).all()} positive={(p>0).all() and (d>0).all()}")
    rows = []
    for cfg in CONFIGS:
        for hold in FOLDS:
            train_folds = [f for f in FOLDS if f != hold]
            p_train = np.concatenate([data[f]["parent"] for f in train_folds])
            d_train = np.concatenate([data[f]["dual"] for f in train_folds])
            a_train = np.concatenate([data[f]["anchor"] for f in train_folds])
            y_train = np.concatenate([data[f]["y"] for f in train_folds])
            pars = fit_gate(cfg["mode"], cfg["ridge"], p_train, d_train, y_train, a_train)
            train_pred, train_gate = apply_gate(pars, p_train, d_train, a_train)
            p_hold = data[hold]["parent"]; d_hold = data[hold]["dual"]; a_hold = data[hold]["anchor"]; y_hold = data[hold]["y"]
            hold_pred, hold_gate = apply_gate(pars, p_hold, d_hold, a_hold)
            parent_train_w = wmape(y_train, p_train); gate_train_w = wmape(y_train, train_pred)
            parent_hold_w = wmape(y_hold, p_hold); gate_hold_w = wmape(y_hold, hold_pred)
            row = {"config": cfg["name"], "seed": cfg["seed"], "holdout": hold, "train_folds": train_folds,
                   "epochs": 0, "fit_parameters": pars,
                   "train_parent_wmape": parent_train_w, "train_gate_wmape": gate_train_w,
                   "outer_parent_wmape": parent_hold_w, "outer_gate_wmape": gate_hold_w,
                   "train_to_outer_gap": float(gate_hold_w - gate_train_w),
                   "score_delta_vs_r25": float(50.0 * (parent_hold_w - gate_hold_w)),
                   "mae_delta_vs_r25": float(np.mean(np.abs(y_hold - hold_pred)) - np.mean(np.abs(y_hold - p_hold))),
                   "finite": bool(np.isfinite(hold_pred).all()), "positive": bool((hold_pred > 0).all()),
                   "gate_min": float(np.min(hold_gate)), "gate_max": float(np.max(hold_gate)),
                   "gate_mean": float(np.mean(hold_gate)), "gate_all_bounded": bool(np.isfinite(hold_gate).all() and np.all((hold_gate >= 0.0) & (hold_gate <= 1.0))),
                   "count": int(len(y_hold)), "parent_meta": data[hold]["meta"]}
            rows.append(row)
            say(f"ROUND28A {cfg['name']} {hold} delta_vs_r25={row['score_delta_vs_r25']:+.9f} train_outer_gap={row['train_to_outer_gap']:+.9f} gate={row['gate_min']:.3f}-{row['gate_max']:.3f}")
    summary = {}
    for cfg in CONFIGS:
        rr = [r for r in rows if r["config"] == cfg["name"]]
        ds = [r["score_delta_vs_r25"] for r in rr]
        summary[cfg["name"]] = {"fold_deltas": ds, "mean": float(np.mean(ds)), "worst_fold": float(min(ds)),
                                  "all_fold_positive": bool(all(x > 0 for x in ds)),
                                  "valid": bool(all(r["finite"] and r["positive"] and r["gate_all_bounded"] for r in rr)),
                                  "gate_ranges": [[r["gate_min"], r["gate_max"]] for r in rr],
                                  "train_to_outer_gaps": [r["train_to_outer_gap"] for r in rr]}
    result = {"round": "28A", "proposal": str(ROOT / "ROUND28A_PROPOSAL.json"), "rows": rows, "summary": summary,
              "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen R25; no official score/test labels.",
              "parent_formula": "R25=0.5*MDV2 + 0.5*mean(6 base + rg12 260957,260958 + ratio32 260960)",
              "alternative_formula": "Dual=0.5*MDV2 + 0.5*mean(6 base + rg12 260957,260958 + ratio32 260959,260960)",
              "no_test_labels_for_fitting": True, "no_official_score": True, "no_zip": True, "no_rl": True,
              "fixed_configs_before_scoring": True, "epochs": 0}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    say("ROUND28A done; no candidate ZIP created")


if __name__ == "__main__":
    main()
