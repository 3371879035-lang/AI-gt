"""Fail-closed target-reparameterisation experiment harness.

This is a third, orthogonal structural proposal for the PC/Dream-RSI batch.
It uses a relative log-duration target *and* a shared low-rank state coupling
the legal furnace groups.  It is deliberately different from the historical
quantile/mixture/spline/simple-log-residual variants: the primary edit is the
shared state construction, not another output calibration curve.

The immutable parent snapshot contains only deployment predictions.  It does
not contain fold-local T2 OOF predictions, so this harness audits the legal
inputs and writes a blocked proposal instead of fabricating a score.  It never
reads the mutable overnight pool, test labels, official scores, or creates a
submission package.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "snapshots" / "parent_t2_20260929_1"
DATA = SNAPSHOT / "data"
OUT = ROOT / "target_reparam"

# Fixed before any result is observed.  These are contemporaneous and legally
# observable furnace fields only; no IDs, row order, or test data are used.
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

FOLDS = {"n_splits": 3, "seed": 904, "split_source": "proposal_only"}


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


def group_state_smoke(frame: pd.DataFrame) -> np.ndarray:
    """Materialise the fixed shared-state inputs without fitting a target.

    Each group contributes a robust location and dispersion.  The candidate
    would learn a two-dimensional *shared state* from these eight summaries,
    then use a constrained relative-log innovation.  This construction smoke
    only verifies shape and finite values; it is not a score.
    """
    parts: list[np.ndarray] = []
    for cols in GROUPS.values():
        a = frame[cols].to_numpy(np.float64)
        med = np.median(a, axis=0)
        mad = np.median(np.abs(a - med), axis=0) * 1.4826
        sd = np.std(a, axis=0)
        scale = np.where(mad > 1e-8, mad, sd)
        scale = np.where(scale > 1e-8, scale, 1.0)
        z = (a - med) / scale
        parts.extend([z.mean(axis=1), np.sqrt(np.mean(z * z, axis=1))])
    state_inputs = np.column_stack(parts)
    # Fixed deterministic projection used solely to check the state pathway.
    # Training will fit this projection inside each outer fold once OOF exists.
    state = np.column_stack([
        state_inputs[:, 0:2].mean(axis=1),
        state_inputs[:, 2:4].mean(axis=1),
        state_inputs[:, 4:6].mean(axis=1),
        state_inputs[:, 6:8].mean(axis=1),
    ])
    state -= state.mean(axis=0, keepdims=True)
    return state


def audit_parent_oof() -> dict:
    """Check only sources inside the immutable snapshot, then fail closed."""
    kit = SNAPSHOT / "T2_repro_kit"
    observed = []
    for p in sorted((kit / "experts").glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            key = "pred" if "pred" in z else list(z.files)[0]
            observed.append({
                "path": str(p.relative_to(SNAPSHOT)).replace("\\", "/"),
                "rows": int(z[key].shape[0]),
                "shape": list(z[key].shape),
            })
    base = kit / "baseline" / "mdv2_time.npz"
    if base.exists():
        with np.load(base, allow_pickle=False) as z:
            key = "base_time" if "base_time" in z else list(z.files)[0]
            observed.append({
                "path": str(base.relative_to(SNAPSHOT)).replace("\\", "/"),
                "rows": int(z[key].shape[0]),
                "shape": list(z[key].shape),
            })
    rows = sorted({x["rows"] for x in observed})
    return {
        "required": "three-fold fold-local T2 Time OOF for all 2754 training rows",
        "required_rows": 2754,
        "available_snapshot_sources": observed,
        "available_rows": rows,
        "strictly_reusable": False,
        "reason": (
            "immutable snapshot has deployment arrays with 322 test rows only; "
            "fold-local parent OOF and fold recipe are absent"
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
    data = samples.merge(features, on="sample_id", how="left", sort=False,
                         validate="one_to_one")
    if data.sample_id.tolist() != samples.sample_id.tolist():
        raise ValueError("sample order changed during merge")
    required = {c for cols in GROUPS.values() for c in cols}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"missing legal group columns: {sorted(missing)}")
    vals = data[sorted(required)].to_numpy(float)
    targets = data[["tap_iron", "tap_time_len"]].to_numpy(float)
    if not np.isfinite(vals).all() or not np.isfinite(targets).all():
        raise ValueError("non-finite legal feature or target")
    if (targets <= 0).any():
        raise ValueError("non-positive target")
    group_info = {}
    for name, cols in GROUPS.items():
        arr = data[cols].to_numpy(np.float64)
        group_info[name] = {
            "columns": cols,
            "rows": int(len(arr)),
            "shape": list(arr.shape),
            "sha256": arr_hash(arr),
            "source": "snapshot/data/train_features.csv + train_samples.csv",
        }
    return {
        "snapshot_id": "parent_t2_20260929_1",
        "parent": "T2_6seed_ProductTime",
        "target": "tap_time_len",
        "target_parameterisation": "log(tap_time_len / fold_local_T2_time)",
        "primary_structural_edit": "shared two-dimensional state coupling four legal feature groups",
        "iron_policy": "inherit frozen parent Iron prediction byte-for-byte",
        "feature_groups": group_info,
        "rows": int(len(data)),
        "folds": FOLDS,
        "target_labels_used_for_fitting": True,
        "test_labels_used": False,
        "shared_pool_read": False,
    }, features, samples


def proposal(audit: dict, oof: dict) -> dict:
    return {
        "proposal_id": "TRS-0001",
        "family": "log_duration_shared_relative_state",
        "status": "blocked_before_training",
        "hypothesis": (
            "A constrained two-dimensional state shared across legal furnace groups "
            "can model relative log-duration innovations around the fold-local T2 "
            "anchor with less variance than independent residual calibrators."
        ),
        "primary_structural_edit": "shared low-rank state coupling before relative-log readout",
        "distinction_from_history": [
            "not quantile regression",
            "not mixture-of-duration experts",
            "not spline output calibration",
            "not an unconstrained additive log residual",
        ],
        "controls": [
            "K0_T2_parent_anchor",
            "shared_state_zero_step",
            "shared_state_one_step",
            "same_capacity_independent_group_readout",
        ],
        "structure": {
            "state_dim": 2,
            "groups": list(GROUPS),
            "target": "r=log(y_time / y_time_parent)",
            "innovation": "clip(tanh(W_state s + W_anchor log(y_parent) + b), -0.06, 0.06)",
            "state_update": "one bounded shared-state update; no free-energy relaxation",
            "fit_scope": "outer-train only; parent anchor is fold-local OOF",
        },
        "parent_oof_audit": oof,
        "feature_audit": audit,
        "comparison": "local frozen-parent exact three-fold Time delta only",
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
            "mutable_shared_pool",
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
    states = group_state_smoke(merged)
    if not np.isfinite(states).all():
        raise ValueError("state construction produced non-finite values")
    oof = audit_parent_oof()
    p = proposal(audit, oof)
    (OUT / "target_reparam_proposal.json").write_text(
        json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    blocked = not oof["strictly_reusable"]
    feedback = {
        "proposal_id": p["proposal_id"],
        "status": "blocked_missing_parent_oof" if blocked else "ready",
        "comparison_boundary": "local frozen-parent exact three-fold Time delta only",
        "metrics": None,
        "reason": oof["reason"] if blocked else None,
        "no_fabricated_result": True,
        "shared_pool_read": False,
        "official_scores_read": False,
        "submission_created": False,
    }
    (OUT / "target_reparam_feedback.json").write_text(
        json.dumps(feedback, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    curve = {
        "proposal_id": p["proposal_id"],
        "status": "not_run",
        "controls": p["controls"],
        "feature_construction_smoke": {
            "state_shape": list(states.shape),
            "state_sha256": arr_hash(states),
            "target_fit": False,
        },
        "curves": [],
        "note": "No score until fold-local T2 OOF, folds and recipe are supplied.",
    }
    (OUT / "target_reparam_curve.json").write_text(
        json.dumps(curve, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "status": feedback["status"],
        "rows": audit["rows"],
        "state_shape": list(states.shape),
        "outputs": [str(x) for x in (
            OUT / "target_reparam_proposal.json",
            OUT / "target_reparam_feedback.json",
            OUT / "target_reparam_curve.json",
        )],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

