"""PC2 (no-attention) audit and deterministic experiment harness.

This program deliberately fails closed when the frozen T2 parent's fold-local
OOF predictions are unavailable.  The immutable snapshot contains the raw
training table and the deployment kit, but the deployment kit only contains
test predictions; it is not a substitute for fold-local OOF.  We therefore
build and hash the legal feature groups, emit the exact PC2 proposal and
controls, and refuse to invent a local delta.

No shared ``research/overnight_20260929/pool`` files are read.  No test labels,
official scores, or submission packages are used or produced.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "snapshots" / "parent_t2_20260929_1"
DATA = SNAPSHOT / "data"
OUT = ROOT / "pc2_no_attention"

# These are deliberately raw, legal, contemporaneous furnace columns.  The
# groups are fixed before looking at any result and contain no target-derived
# or anonymous-id features.
GROUPS = {
    "furnace": [
        "air_volume", "cold_air_press", "hot_air_press", "furnace_top_press",
        "upper_press_diff", "lower_press_diff", "total_press_diff",
        "air_press_ratio",
    ],
    "thermal": [
        "oxygen", "hot_air_temp", "humidity", "furnace_top_temp_avg",
        "air_speed", "furnace_throat_temp",
    ],
    "burden": [
        "coal_rate", "gas_rate", "pig", "all_quality", "consumption",
        "fuel_rate", "coke_rate",
    ],
    "operation": ["spout_no"],
}

FOLDS = {"n_splits": 3, "seed": 903, "split_source": "proposal_only"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def arr_hash(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str((a.dtype.str, a.shape)).encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def make_group_summary(frame: pd.DataFrame, groups: dict[str, list[str]] = GROUPS) -> np.ndarray:
    """Make four legal, deterministic group summaries.

    This is the feature construction used by the PC2 proposal, independent of
    any parent prediction.  Each group contributes a mean and a within-group
    spread after column-wise robust scaling.  It is intentionally a plain
    summary, rather than an attention or an unconstrained high-capacity model.
    The scaler must be fitted on the outer training part in a real fold.
    """
    blocks = []
    for cols in groups.values():
        a = frame[cols].to_numpy(np.float64)
        med = np.median(a, axis=0)
        scale = np.median(np.abs(a - med), axis=0) * 1.4826
        scale = np.where(scale > 1e-8, scale, np.std(a, axis=0))
        scale = np.where(scale > 1e-8, scale, 1.0)
        z = (a - med) / scale
        blocks.extend((z.mean(axis=1), np.sqrt(np.mean(z * z, axis=1))))
    return np.column_stack(blocks)


def _ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form deterministic ridge fit used only after parent OOF exists."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    z = (x - mu) / sd
    design = np.column_stack([np.ones(len(z)), z])
    reg = np.eye(design.shape[1]) * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
    return np.asarray([mu, sd]), coef


def pc2_controls(
    group_train: np.ndarray,
    group_eval: np.ndarray,
    parent_log_train: np.ndarray,
    parent_log_eval: np.ndarray,
    log_target_train: np.ndarray,
    *,
    cap_log: float = 0.04,
    alpha: float = 1e-3,
) -> dict[str, np.ndarray]:
    """Return K0/plain/reliability/bounded-residual predictions.

    The caller must supply *fold-local* parent predictions.  Passing fitted
    predictions or test labels would violate the experiment boundary; the
    main harness therefore does not call this until the OOF gate is satisfied.
    ``group_*`` has shape ``(n, 8)`` (mean/spread per four groups).
    """
    if group_train.ndim != 2 or group_train.shape[1] != 8:
        raise ValueError("expected four legal groups represented by 8 summaries")
    if len(group_train) != len(parent_log_train) or len(group_train) != len(log_target_train):
        raise ValueError("outer-train arrays have inconsistent lengths")
    models = []
    innovations = []
    reliabilities = []
    for j in range(4):
        sl = slice(2 * j, 2 * j + 2)
        stats, coef = _ridge_fit(group_train[:, sl], log_target_train - parent_log_train, alpha)
        z = (group_train[:, sl] - stats[0]) / stats[1]
        resid = (log_target_train - parent_log_train) - np.column_stack([np.ones(len(z)), z]) @ coef
        models.append((sl, stats, coef))
        innovations.append(resid)
        reliabilities.append(1.0 / (float(np.mean(resid * resid)) + 1e-8))
    def eval_innovation(x: np.ndarray, model: tuple[slice, np.ndarray, np.ndarray]) -> np.ndarray:
        sl, stats, coef = model
        z = (x[:, sl] - stats[0]) / stats[1]
        return np.column_stack([np.ones(len(z)), z]) @ coef
    group_eval_innov = np.column_stack([eval_innovation(group_eval, m) for m in models])
    weights = np.asarray(reliabilities, float)
    weights /= weights.sum()
    plain = group_eval_innov.mean(axis=1)
    reliable = group_eval_innov @ weights
    # The control has the same eight summary inputs and one linear readout,
    # with exactly the same log residual cap as the posterior branch.
    stats, coef = _ridge_fit(group_train, log_target_train - parent_log_train, alpha)
    z = (group_eval - stats[0]) / stats[1]
    bounded = np.clip(np.column_stack([np.ones(len(z)), z]) @ coef, -cap_log, cap_log)
    return {
        "k0": np.exp(parent_log_eval),
        "k1_plain": np.exp(parent_log_eval + np.clip(plain, -cap_log, cap_log)),
        "k1_reliability_weighted": np.exp(parent_log_eval + np.clip(reliable, -cap_log, cap_log)),
        "same_capacity_bounded_residual": np.exp(parent_log_eval + bounded),
    }


def fail_closed_parent_oof_audit() -> dict:
    """Return the only parent sources actually present in the snapshot.

    ``T2_repro_kit/experts`` and ``baseline`` are 322-row deployment arrays.
    They have no 2754-row fold-local predictions and cannot be used to score a
    three-fold Time delta.  We intentionally do not search outside SNAPSHOT;
    in particular, this function never opens the historical mutable pool.
    """
    kit = SNAPSHOT / "T2_repro_kit"
    observed = []
    for p in sorted((kit / "experts").glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            observed.append({"path": str(p.relative_to(SNAPSHOT)).replace("\\", "/"),
                             "rows": int(z["pred"].shape[0]),
                             "columns": list(z["pred"].shape)})
    base = kit / "baseline" / "mdv2_time.npz"
    if base.exists():
        with np.load(base, allow_pickle=False) as z:
            observed.append({"path": str(base.relative_to(SNAPSHOT)).replace("\\", "/"),
                             "rows": int(z["base_time"].shape[0]),
                             "columns": list(z["base_time"].shape)})
    return {
        "required": "three-fold fold-local T2 parent OOF for all 2754 training rows",
        "available_snapshot_sources": observed,
        "required_rows": 2754,
        "available_rows": sorted({x["rows"] for x in observed}),
        "strictly_reusable": False,
        "reason": (
            "snapshot deployment arrays contain 322 test rows only; no parent OOF "
            "predictions or fold-local recipe are present"
        ),
    }


def build_audit() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    train_f = DATA / "train_features.csv"
    train_s = DATA / "train_samples.csv"
    if not train_f.exists() or not train_s.exists():
        raise FileNotFoundError("immutable snapshot train files are missing")
    features = pd.read_csv(train_f)
    samples = pd.read_csv(train_s)
    if not features.sample_id.is_unique or not samples.sample_id.is_unique:
        raise ValueError("duplicate sample_id")
    if set(features.sample_id) != set(samples.sample_id):
        raise ValueError("feature/sample ID sets differ")
    data = samples.merge(features, on="sample_id", how="left", sort=False,
                         validate="one_to_one")
    if data.sample_id.tolist() != samples.sample_id.tolist():
        raise ValueError("sample order changed during merge")
    missing = {c for cols in GROUPS.values() for c in cols} - set(data.columns)
    if missing:
        raise ValueError(f"missing legal group columns: {sorted(missing)}")
    vals = data[list({c for cols in GROUPS.values() for c in cols})].to_numpy(float)
    if not np.isfinite(vals).all():
        raise ValueError("non-finite legal feature value")
    if not np.isfinite(data[["tap_iron", "tap_time_len"]].to_numpy(float)).all():
        raise ValueError("non-finite target")
    if (data[["tap_iron", "tap_time_len"]].to_numpy(float) <= 0).any():
        raise ValueError("non-positive target")

    # Hash each group in source row order.  These hashes become part of the
    # proposal and make accidental feature/pool drift visible.
    group_info = {}
    for name, cols in GROUPS.items():
        a = data[cols].to_numpy(np.float64)
        group_info[name] = {
            "columns": cols,
            "rows": int(len(a)),
            "shape": list(a.shape),
            "sha256": arr_hash(a),
            "source": "snapshot/data/train_features.csv + train_samples.csv",
        }
    return {
        "snapshot_id": "parent_t2_20260929_1",
        "parent": "T2_6seed_ProductTime",
        "target": "tap_time_len",
        "iron_policy": "inherit frozen parent iron prediction byte-for-byte; not evaluated here",
        "feature_groups": group_info,
        "rows": int(len(data)),
        "columns_available": list(data.columns),
        "folds": FOLDS,
        "target_labels_used_for_fitting": True,
        "test_labels_used": False,
        "shared_pool_read": False,
    }, features, samples


def proposal(audit: dict, parent_oof: dict) -> dict:
    return {
        "proposal_id": "PC2-0001",
        "family": "pc2_posterior_no_attention",
        "status": "blocked_before_training",
        "hypothesis": (
            "A single reliability-weighted innovation posterior anchored by the "
            "fold-local T2 Time prediction can improve held-out Time WMAPE more "
            "reliably than an unconstrained residual or free-energy relaxation."
        ),
        "primary_structural_edit": "one reliability-weighted posterior update; no attention",
        "controls": [
            "K0_parent_anchor",
            "K1_plain_average",
            "K1_reliability_weighted",
            "same_capacity_bounded_log_residual",
        ],
        "posterior": {
            "latent_dim": 2,
            "steps": [0, 1],
            "ridge": 0.001,
            "residual_cap_log": 0.04,
            "reliability_fit": "outer_train_only",
            "groups": list(GROUPS),
        },
        "feature_audit": audit,
        "parent_oof_audit": parent_oof,
        "comparison": "local_parent_exact_delta_only; no official score",
        "promotion_gates": {
            "three_outer_folds": True,
            "mean_exact_time_delta_positive": True,
            "at_least_two_folds_positive": True,
            "second_seed_required": True,
            "train_outer_gap_max": 0.0025,
            "cold_run_prediction_hash_equal": True,
            "iron_unchanged": True,
        },
        "prohibitions": [
            "shared_mutable_pool",
            "test_labels",
            "official_score_selection",
            "submission_zip",
            "RL",
        ],
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    audit, features, samples = build_audit()
    merged = samples.merge(features, on="sample_id", how="left", sort=False,
                           validate="one_to_one")
    # Construction-only smoke: this does not fit a target model or evaluate a
    # score.  It proves the four legal groups can be materialized from the
    # immutable snapshot and records the resulting shape/hash.
    group_summary = make_group_summary(merged)
    parent_oof = fail_closed_parent_oof_audit()
    p = proposal(audit, parent_oof)
    (OUT / "pc2_proposal.json").write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")

    blocked = not parent_oof["strictly_reusable"]
    feedback = {
        "proposal_id": p["proposal_id"],
        "status": "blocked_missing_parent_oof" if blocked else "ready",
        "comparison_boundary": "local parent exact three-fold Time delta only",
        "metrics": None,
        "reason": parent_oof["reason"] if blocked else None,
        "no_fabricated_result": True,
        "shared_pool_read": False,
        "official_scores_read": False,
        "submission_created": False,
    }
    (OUT / "pc2_feedback.json").write_text(json.dumps(feedback, ensure_ascii=False, indent=2), encoding="utf-8")
    curve = {
        "proposal_id": p["proposal_id"],
        "status": "not_run",
        "controls": p["controls"],
        "feature_construction_smoke": {
            "shape": list(group_summary.shape),
            "sha256": arr_hash(group_summary),
            "target_fit": False,
        },
        "curves": [],
        "note": "No training or score is recorded until fold-local T2 parent OOF is supplied.",
    }
    (OUT / "pc2_curve.json").write_text(json.dumps(curve, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": feedback["status"],
        "rows": audit["rows"],
        "groups": {k: v["shape"] for k, v in audit["feature_groups"].items()},
        "outputs": [str(x) for x in (OUT / "pc2_proposal.json", OUT / "pc2_feedback.json", OUT / "pc2_curve.json")],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
