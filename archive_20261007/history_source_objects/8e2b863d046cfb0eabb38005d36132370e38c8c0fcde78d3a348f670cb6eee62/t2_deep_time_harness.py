"""Fail-closed T2 Time deepening harness.

This is a *new structural line*, not a seed/epoch sweep: it represents the
six frozen T2 expert predictions as a disagreement state (location, signed
deviations, robust spread and pairwise conflict) and proposes a bounded
heteroscedastic state update.  It cannot claim a local delta until the
immutable snapshot contains fold-local T2 OOF predictions.  The deployment
kit has only 322 test predictions, so this script records a deterministic
deployment-shape smoke and blocks training rather than treating test arrays as
training OOF.

No shared mutable ``pool`` is read.  No test labels, official scores, RL or
submission package are used.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "snapshots" / "parent_t2_20260929_1"
KIT = SNAPSHOT / "T2_repro_kit"
OUT = ROOT / "t2_deep_time"
PARENT = "T2_6seed_ProductTime"
SNAPSHOT_ID = "parent_t2_20260929_1"
SEEDS = (261201, 261202)
EXPERT_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def hash_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str((a.dtype.str, a.shape)).encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def set_determinism(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", "0")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def load_manifest() -> dict[str, Any]:
    p = SNAPSHOT / "snapshot_manifest.json"
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))


def audit_frozen_experts() -> dict[str, Any]:
    """Audit only frozen deployment arrays; no score is computed."""
    entries = []
    values = []
    for seed in EXPERT_SEEDS:
        p = KIT / "experts" / f"pred_{seed}.npz"
        if not p.exists():
            raise FileNotFoundError(p)
        with np.load(p, allow_pickle=False) as z:
            if "pred" not in z or z["pred"].shape != (322, 2):
                raise ValueError(f"unexpected expert array: {p}")
            arr = np.asarray(z["pred"], dtype=np.float64)
        if not np.isfinite(arr).all() or (arr <= 0).any():
            raise ValueError(f"non-finite/non-positive frozen expert: {p}")
        values.append(arr[:, 1])
        entries.append({
            "seed": seed,
            "path": str(p.relative_to(SNAPSHOT)).replace("\\", "/"),
            "rows": int(arr.shape[0]),
            "shape": list(arr.shape),
            "sha256": sha256(p),
        })
    experts = np.column_stack(values)
    base_path = KIT / "baseline" / "mdv2_time.npz"
    with np.load(base_path, allow_pickle=False) as z:
        base = np.asarray(z["base_time"], dtype=np.float64)
    if base.shape != (322,) or not np.isfinite(base).all() or (base <= 0).any():
        raise ValueError("invalid frozen MDV2 deployment array")
    return {
        "parent": PARENT,
        "snapshot_id": SNAPSHOT_ID,
        "expert_entries": entries,
        "base": {
            "path": str(base_path.relative_to(SNAPSHOT)).replace("\\", "/"),
            "rows": int(base.shape[0]),
            "sha256": sha256(base_path),
        },
        "time_column": "pred[:, 1]",
        "rows": int(experts.shape[0]),
        "expert_matrix_shape": list(experts.shape),
        "expert_matrix_sha256": hash_array(experts),
        "test_labels_used": False,
        "shared_pool_read": False,
    }, experts, base


def disagreement_state(experts: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Construct a structural disagreement state for deployment smoke only.

    The first six columns preserve signed expert deviations from the robust
    center; the remaining columns encode robust spread, pairwise conflict,
    center-anchor innovation and a scale estimate.  This is not a prediction
    of the target and is deliberately not used to report a score.
    """
    logs = np.log(experts)
    center = np.median(logs, axis=1, keepdims=True)
    dev = logs - center
    mad = np.median(np.abs(dev), axis=1, keepdims=True)
    q10 = np.quantile(logs, 0.1, axis=1, keepdims=True)
    q90 = np.quantile(logs, 0.9, axis=1, keepdims=True)
    pair = np.sqrt(np.mean((dev[:, :, None] - dev[:, None, :]) ** 2, axis=(1, 2), keepdims=True))
    innovation = center - np.log(np.asarray(anchor)[:, None])
    dispersion = np.sqrt(np.mean(dev * dev, axis=1, keepdims=True))
    state = np.column_stack([dev, center, mad, q90 - q10, pair.reshape(-1, 1), innovation, dispersion])
    return np.asarray(state, dtype=np.float64)


def architecture_smoke(state: np.ndarray, anchor: np.ndarray, seed: int = SEEDS[0]) -> dict[str, Any]:
    """Exercise a zero-initialized bounded two-state update, no labels."""
    set_determinism(seed)
    try:
        import torch
        from torch import nn
    except Exception as exc:
        return {"status": "blocked_missing_torch", "error": str(exc)}

    class DisagreementState(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.fast = nn.Linear(d, 4)
            self.slow = nn.Linear(d + 4, 4)
            self.readout = nn.Linear(8, 1)
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)

        def forward(self, x: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
            fast = torch.tanh(self.fast(x))
            slow = torch.tanh(self.slow(torch.cat([x, fast], dim=-1)))
            # One bounded innovation update, not a free energy minimizer.
            fast2 = torch.tanh(fast + 0.1 * (torch.tanh(self.slow(torch.cat([x, slow], dim=-1))) - fast))
            delta = 0.06 * torch.tanh(self.readout(torch.cat([fast2, slow], dim=-1))).squeeze(-1)
            return anchor + delta.unsqueeze(-1)

    model = DisagreementState(state.shape[1]).eval()
    x = torch.tensor(state[: min(8, len(state))], dtype=torch.float32)
    a = torch.tensor(np.log(np.asarray(anchor[: len(x)]))[:, None], dtype=torch.float32)
    with torch.no_grad():
        y1 = model(x, a).cpu().numpy()
        y2 = model(x, a).cpu().numpy()
    return {
        "status": "ok",
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "input_shape": list(x.shape),
        "output_shape": list(y1.shape),
        "output_sha256": hash_array(y1),
        "repeat_equal": bool(np.array_equal(y1, y2)),
        "zero_init_anchor_equal": bool(np.array_equal(y1, a.numpy())),
        "bounded_log_cap": 0.06,
    }


def audit_parent_oof() -> dict[str, Any]:
    """Find only declared fold-local OOF inside this frozen snapshot."""
    candidates = [
        SNAPSHOT / "parent_time_oof.npz",
        KIT / "parent_time_oof.npz",
        KIT / "oof" / "time.npy",
    ]
    found = []
    for p in candidates:
        if not p.exists():
            continue
        try:
            if p.suffix == ".npz":
                with np.load(p, allow_pickle=False) as z:
                    a = z["time"] if "time" in z else z[z.files[0]]
            else:
                a = np.load(p, allow_pickle=False)
            found.append({
                "path": str(p.relative_to(SNAPSHOT)).replace("\\", "/"),
                "shape": list(a.shape),
                "sha256": sha256(p),
                "valid": bool(a.shape == (2754,) and np.isfinite(a).all()),
            })
        except Exception as exc:
            found.append({"path": str(p.relative_to(SNAPSHOT)), "valid": False, "error": str(exc)})
    valid = [x for x in found if x.get("valid")]
    return {
        "required": "fold-local T2 Time OOF for 2754 rows plus fold ids",
        "candidates": found,
        "available": bool(valid),
        "strictly_reusable": bool(valid),
        "reason": None if valid else (
            "snapshot contains 322-row deployment arrays only; no fold-local T2 "
            "OOF is available, so this line is blocked before fitting"
        ),
    }


def write_records() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    audit, experts, base = audit_frozen_experts()
    state = disagreement_state(experts, base)
    oof = audit_parent_oof()
    smoke = architecture_smoke(state, base)
    proposal = {
        "proposal_id": "T2DT-0001",
        "family": "t2_structured_disagreement_heteroscedastic_state",
        "status": "blocked_before_training" if not oof["strictly_reusable"] else "ready",
        "hypothesis": (
            "The six T2 expert Time forecasts contain structured signed disagreement "
            "and scale information. A low-capacity two-state update conditioned on "
            "that disagreement, anchored to fold-local T2 Time, may improve outer "
            "Time WMAPE without a free residual gate."
        ),
        "primary_structural_edit": "signed expert-disagreement state + bounded fast/slow innovation",
        "controls": [
            "T2_parent_exact",
            "disagreement_state_zero_update",
            "disagreement_state_one_update",
            "same_capacity_linear_residual",
        ],
        "config": {
            "expert_count": 6,
            "state_features": 12,
            "state_components": [
                "six_signed_log_expert_deviations",
                "robust_center",
                "mad",
                "q90_minus_q10",
                "pairwise_conflict",
                "center_minus_mdV2_anchor",
                "rms_disagreement",
            ],
            "latent_fast": 4,
            "latent_slow": 4,
            "steps": [0, 1],
            "log_residual_cap": 0.06,
            "zero_init_residual": True,
            "folds": 3,
            "seeds": list(SEEDS),
        },
        "input_audit": audit,
        "parent_oof_audit": oof,
        "comparison_boundary": "local parent exact three-fold Time delta only",
        "iron_policy": "inherit frozen parent Iron prediction byte-for-byte; not touched",
        "prohibitions": ["shared_mutable_pool", "test_labels", "official_scores", "RL", "submission_zip", "parameter_only_sweep"],
        "promotion_gates": {
            "three_outer_folds": True,
            "mean_exact_time_delta_positive": True,
            "at_least_two_folds_positive": True,
            "second_seed_required": True,
            "train_outer_gap_max": 0.0025,
            "cold_run_prediction_hash_equal": True,
            "iron_unchanged": True,
        },
    }
    feedback = {
        "proposal_id": proposal["proposal_id"],
        "status": proposal["status"],
        "comparison_boundary": proposal["comparison_boundary"],
        "metrics": None,
        "parent_oof": oof,
        "deployment_smoke": smoke,
        "no_fabricated_result": True,
        "shared_pool_read": False,
        "official_scores_read": False,
        "submission_created": False,
    }
    curve = {
        "proposal_id": proposal["proposal_id"],
        "status": "not_run_missing_parent_oof" if not oof["strictly_reusable"] else "ready_for_matched_controls",
        "controls": proposal["controls"],
        "state_shape": list(state.shape),
        "state_sha256": hash_array(state),
        "curves": [],
        "note": "Architecture smoke only; no target fit or local score until fold-local parent OOF is supplied.",
    }
    (OUT / "t2_deep_time_proposal.json").write_text(json.dumps(proposal, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "t2_deep_time_feedback.json").write_text(json.dumps(feedback, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "t2_deep_time_curve.json").write_text(json.dumps(curve, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"proposal": proposal, "feedback": feedback, "curve": curve}


def main() -> int:
    rec = write_records()
    print(json.dumps({
        "status": rec["feedback"]["status"],
        "parent_oof_available": rec["feedback"]["parent_oof"]["available"],
        "smoke": rec["feedback"]["deployment_smoke"],
        "output_dir": str(OUT),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
