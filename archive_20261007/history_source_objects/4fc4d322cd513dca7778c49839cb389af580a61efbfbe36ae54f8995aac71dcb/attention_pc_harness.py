"""Deterministic Attention-PC harness for the frozen T2 parent.

This file contains the *small* Attention + predictive-coding candidate and its
matched controls.  It deliberately fails closed until fold-local T2 parent
OOF predictions are present in the immutable snapshot.  The deployment kit
contains only 322-row test predictions, which cannot be used to measure a
three-fold training delta.  Consequently this script may emit an architecture
smoke record, but it must never fabricate a score or train against a proxy
parent.

The harness never reads ``research/**/pool`` and never opens test labels.  The
only allowed training target is ``train_samples.tap_time_len`` from the frozen
snapshot.  Iron is represented only by an inheritance assertion; this line
does not create a submission package.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "snapshots" / "parent_t2_20260929_1"
DATA = SNAPSHOT / "data"
OUT = ROOT / "pc_attention"

GROUPS: dict[str, list[str]] = {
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

SNAPSHOT_ID = "parent_t2_20260929_1"
PARENT = "T2_6seed_ProductTime"
SEEDS = (261101, 261102)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_array(value: np.ndarray) -> str:
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str((a.dtype.str, a.shape)).encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def _set_determinism(seed: int) -> None:
    """Set deterministic CPU behavior for the smoke and future train path."""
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
        # Torch is an optional runtime for the audit itself.  Missing torch is
        # recorded by the caller and never silently replaced with a score.
        pass


def _load_snapshot() -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = SNAPSHOT / "snapshot_manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    features = pd.read_csv(DATA / "train_features.csv")
    samples = pd.read_csv(DATA / "train_samples.csv")
    if len(features) != 2754 or len(samples) != 2754:
        raise ValueError("unexpected snapshot row count")
    if not features.sample_id.is_unique or not samples.sample_id.is_unique:
        raise ValueError("duplicate sample_id in snapshot")
    if features.sample_id.tolist() != samples.sample_id.tolist():
        raise ValueError("feature/sample order changed in snapshot")
    # The exact hashes are read from the manifest instead of trusting mtime.
    by_path = {x["path"]: x["sha256"] for x in json.loads(manifest.read_text(encoding="utf-8"))["files"]}
    for rel in ("data/train_features.csv", "data/train_samples.csv"):
        p = SNAPSHOT / rel
        expected = by_path.get(rel)
        if expected is None or _sha256(p) != expected:
            raise ValueError(f"snapshot hash mismatch: {rel}")
    return features, samples


def audit_legal_inputs() -> dict[str, Any]:
    features, samples = _load_snapshot()
    all_feature_cols = [c for name, cols in GROUPS.items() if name != "operation" for c in cols]
    missing = sorted(set(all_feature_cols) - set(features.columns) | {"spout_no", "tap_time_len"} - set(samples.columns))
    if missing:
        raise ValueError(f"missing legal columns: {missing}")
    # ``spout_no`` is a contemporaneous sample field, not a furnace feature.
    # Keep it in the immutable merge explicitly so the group hash records the
    # actual legal source and cannot silently fall back to an ID-derived value.
    merged = features.merge(samples[["sample_id", "spout_no", "tap_time_len"]], on="sample_id", how="left", sort=False, validate="one_to_one")
    all_cols = [c for cols in GROUPS.values() for c in cols]
    x = merged[all_cols].to_numpy(np.float64)
    y = merged["tap_time_len"].to_numpy(np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("non-finite or non-positive legal training values")
    group_hashes = {}
    for name, cols in GROUPS.items():
        arr = merged[cols].to_numpy(np.float64)
        group_hashes[name] = {
            "columns": cols,
            "shape": list(arr.shape),
            "sha256": _hash_array(arr),
            "source": "immutable snapshot/data/train_features.csv + train_samples.csv for spout_no",
        }
    return {
        "snapshot_id": SNAPSHOT_ID,
        "parent": PARENT,
        "rows": len(features),
        "groups": group_hashes,
        "target": "tap_time_len",
        "target_source": "immutable snapshot/data/train_samples.csv",
        "test_labels_used": False,
        "shared_pool_read": False,
    }


def audit_parent_oof() -> dict[str, Any]:
    """Locate only a declared parent OOF artifact inside the frozen snapshot.

    The parent kit intentionally contains test arrays only.  We therefore
    return a hard block instead of using a newly-trained proxy as T2 OOF.
    """
    candidates = [
        SNAPSHOT / "parent_time_oof.npz",
        SNAPSHOT / "T2_repro_kit" / "parent_time_oof.npz",
        SNAPSHOT / "T2_repro_kit" / "oof" / "time.npy",
    ]
    found = []
    for path in candidates:
        if not path.exists():
            continue
        try:
            if path.suffix == ".npz":
                with np.load(path, allow_pickle=False) as z:
                    keys = list(z.files)
                    arr = z["time"] if "time" in z else z[keys[0]]
            else:
                arr = np.load(path, allow_pickle=False)
            found.append({
                "path": str(path.relative_to(SNAPSHOT)).replace("\\", "/"),
                "shape": list(arr.shape),
                "sha256": _sha256(path),
                "valid": bool(arr.shape == (2754,) and np.isfinite(arr).all()),
            })
        except Exception as exc:
            found.append({"path": str(path.relative_to(SNAPSHOT)), "error": str(exc), "valid": False})
    valid = [x for x in found if x.get("valid")]
    return {
        "required": "fold-local T2 Time OOF for all 2754 train rows plus fold ids",
        "candidates": found,
        "available": bool(valid),
        "strictly_reusable": bool(valid),
        "reason": None if valid else (
            "immutable snapshot contains deployment/test arrays only; no fold-local "
            "T2 parent OOF is available, so no local delta or candidate may be trained"
        ),
    }


@dataclass(frozen=True)
class AttentionConfig:
    width: int = 8
    groups: int = 4
    residual_cap_log: float = 0.08
    pc_steps: int = 3
    pc_energy_weight: float = 0.05
    zero_init_residual: bool = True


def build_model_smoke(config: AttentionConfig, seed: int) -> dict[str, Any]:
    """Instantiate and deterministically exercise the architecture only.

    The smoke has no labels and returns no score.  This catches missing torch,
    shape mistakes, accidental random hash use, and nondeterministic outputs.
    """
    _set_determinism(seed)
    try:
        import torch
        from torch import nn
    except Exception as exc:
        return {"status": "blocked_missing_torch", "error": str(exc)}

    class AdditiveAttentionPC(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d = config.width
            self.token = nn.Linear(2, d, bias=True)
            self.query = nn.Parameter(torch.zeros(d))
            self.score = nn.Linear(d, 1, bias=False)
            self.state = nn.Linear(d + 1, d, bias=True)
            self.state_to_token = nn.Linear(d, d, bias=False)
            self.readout = nn.Linear(d + 1, 1, bias=True)
            if config.zero_init_residual:
                nn.init.zeros_(self.readout.weight)
                nn.init.zeros_(self.readout.bias)

        def forward(self, group_stats: torch.Tensor, anchor_log: torch.Tensor) -> torch.Tensor:
            # group_stats: [batch, 4, 2] (fit-on-training standardized mean/std)
            t = torch.tanh(self.token(group_stats))
            logits = self.score(torch.tanh(t + self.query)).squeeze(-1)
            w = torch.softmax(logits, dim=-1)
            ctx = torch.sum(t * w.unsqueeze(-1), dim=1)
            z = torch.tanh(self.state(torch.cat([ctx, anchor_log], dim=-1)))
            for _ in range(config.pc_steps):
                # Predictive-coding-style state relaxation; input groups are
                # fixed, and only the latent explanation is updated.
                z_pred = self.state_to_token(z)
                z = torch.tanh(z + 0.1 * (ctx - z_pred))
            delta = config.residual_cap_log * torch.tanh(
                self.readout(torch.cat([z, anchor_log], dim=-1)).squeeze(-1)
            )
            return anchor_log + delta.unsqueeze(-1)

    # Fixed toy shape checks architecture, not a benchmark.
    x = torch.zeros((5, config.groups, 2), dtype=torch.float32)
    anchor = torch.zeros((5, 1), dtype=torch.float32)
    model = AdditiveAttentionPC().eval()
    with torch.no_grad():
        out1 = model(x, anchor).detach().cpu().numpy()
    _set_determinism(seed)
    model2 = AdditiveAttentionPC().eval()
    model2.load_state_dict(model.state_dict())
    with torch.no_grad():
        out2 = model2(x, anchor).detach().cpu().numpy()
    return {
        "status": "ok",
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "output_shape": list(out1.shape),
        "output_sha256": _hash_array(out1),
        "repeat_equal": bool(np.array_equal(out1, out2)),
        "zero_init_output_equal_anchor": bool(np.array_equal(out1, anchor.numpy())),
        "config": asdict(config),
    }


def write_records() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    audit = audit_legal_inputs()
    oof = audit_parent_oof()
    smoke = build_model_smoke(AttentionConfig(), SEEDS[0])
    proposal = {
        "proposal_id": "PCA-0001",
        "family": "attention_predictive_coding",
        "status": "blocked_before_training" if not oof["strictly_reusable"] else "ready",
        "hypothesis": (
            "A low-capacity additive attention over legal grouped furnace inputs, "
            "with a bounded latent predictive-coding state update anchored at the "
            "fold-local T2 Time prediction, can reduce held-out Time WMAPE."
        ),
        "primary_structural_edit": "one-layer additive attention plus PC state relaxation",
        "controls": ["T2_parent", "attention_no_pc", "attention_pc0", "attention_pc3"],
        "config": asdict(AttentionConfig()),
        "seeds": list(SEEDS),
        "input_audit": audit,
        "parent_oof_audit": oof,
        "comparison_boundary": "local parent exact three-fold Time delta only",
        "iron_policy": "inherit frozen parent Iron predictions byte-for-byte; not touched",
        "prohibitions": ["shared_mutable_pool", "test_labels", "official_scores", "RL", "submission_zip"],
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
        "parent_oof": oof,
        "smoke": smoke,
        "metrics": None,
        "no_fabricated_result": True,
        "shared_pool_read": False,
        "official_scores_read": False,
        "submission_created": False,
    }
    curve = {
        "proposal_id": proposal["proposal_id"],
        "status": "not_run_missing_parent_oof" if not oof["strictly_reusable"] else "ready_for_matched_controls",
        "controls": proposal["controls"],
        "curves": [],
        "note": "No score is recorded until immutable fold-local T2 OOF is available.",
    }
    (OUT / "attention_pc_proposal.json").write_text(json.dumps(proposal, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "attention_pc_feedback.json").write_text(json.dumps(feedback, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "attention_pc_curve.json").write_text(json.dumps(curve, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"proposal": proposal, "feedback": feedback, "curve": curve}


def main() -> int:
    rec = write_records()
    print(json.dumps({
        "status": rec["feedback"]["status"],
        "parent_oof_available": rec["feedback"]["parent_oof"]["available"],
        "smoke": rec["feedback"]["smoke"],
        "output_dir": str(OUT),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
