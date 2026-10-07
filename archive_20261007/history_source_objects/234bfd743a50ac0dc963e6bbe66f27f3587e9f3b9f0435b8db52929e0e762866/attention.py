"""Attention-PC proxy experiment on the immutable nested research parent.

This experiment is deliberately a *reconstructed-proxy* screen.  It uses the
fold-local parent predictions in ``research_parent_nested_20260930_1`` and
never reads the mutable pool, test labels, or the deployment result.  The
``parent_iron_outer_valid`` field is expected to be NaN and is excluded from
all metrics.  No submission artifact is produced.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "snapshots" / "research_parent_nested_20260930_1"
OUT = Path(__file__).resolve().parent / "run"
SEEDS = (261101, 261102)
VARIANTS = ("linear", "attention_pc0", "attention_pc1", "attention_pc3")
GROUPS = {
    "furnace": ["air_volume", "cold_air_press", "hot_air_press", "furnace_top_press", "upper_press_diff", "lower_press_diff", "total_press_diff", "air_press_ratio"],
    "thermal": ["oxygen", "hot_air_temp", "humidity", "furnace_top_temp_avg", "air_speed", "furnace_throat_temp"],
    "burden": ["coal_rate", "gas_rate", "pig", "all_quality", "consumption", "fuel_rate", "coke_rate"],
    "operation": ["spout_no"],
}
GROUP_NAMES = tuple(GROUPS)
CAP = 0.08


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def sha256_arr(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str((a.dtype.str, a.shape)).encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def set_det(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    # PyTorch forbids changing inter-op threads after the first parallel op;
    # keep the setting idempotent across the many fold/seed cold runs.
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    manifest_path = SNAP / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "READY_NESTED_RESEARCH_PARENT":
        raise RuntimeError(f"nested snapshot not ready: {manifest.get('status')}")
    if manifest.get("shared_pool_read") or manifest.get("test_labels_used") or manifest.get("official_score_read"):
        raise RuntimeError("nested snapshot violates research boundary")
    for rel, expected in manifest["artifacts"].items():
        p = SNAP / rel
        if p.exists() and sha256_file(p) != expected:
            raise RuntimeError(f"artifact hash mismatch: {rel}")
    f = pd.read_csv(SNAP / "data" / "train_features.csv")
    s = pd.read_csv(SNAP / "data" / "train_samples.csv")
    if len(f) != 2754 or len(s) != 2754 or f.sample_id.tolist() != s.sample_id.tolist():
        raise RuntimeError("frozen train row/order mismatch")
    if not f.sample_id.is_unique or not s.sample_id.is_unique:
        raise RuntimeError("duplicate sample_id")
    cols = [c for cs in GROUPS.values() for c in cs]
    if sorted(set(cols) - set(f.columns) - {"spout_no"}) or "spout_no" not in s.columns or "tap_time_len" not in s.columns:
        raise RuntimeError("missing legal feature/target")
    return f, s, manifest


def group_stats(train_f: pd.DataFrame, valid_f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build four group mean/std tokens with scaler fitted on outer train only."""
    all_cols = [c for n, cs in GROUPS.items() if n != "operation" for c in cs]
    mu = train_f[all_cols].astype(float).mean()
    sd = train_f[all_cols].astype(float).std(ddof=0).replace(0.0, 1.0)
    def make(df: pd.DataFrame) -> np.ndarray:
        tokens = []
        for name, cols in GROUPS.items():
            if name == "operation":
                a = ((df[cols].astype(float) - mu.reindex(cols, fill_value=0.0)) / sd.reindex(cols, fill_value=1.0)).to_numpy(float)
            else:
                a = ((df[cols].astype(float) - mu[cols]) / sd[cols]).to_numpy(float)
            tokens.append(np.column_stack([a.mean(axis=1), a.std(axis=1)]))
        return np.stack(tokens, axis=1).astype(np.float32)
    return make(train_f), make(valid_f), {"columns": all_cols, "mean": mu.to_dict(), "std": sd.to_dict(), "groups": GROUPS}


def wmape(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.abs(np.asarray(y) - np.asarray(pred)).sum() / np.abs(np.asarray(y)).sum())


def fit_variant(xtr: np.ndarray, xva: np.ndarray, atr: np.ndarray, ava: np.ndarray, ytr: np.ndarray, variant: str, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    import torch
    from torch import nn
    set_det(seed)
    xt = torch.tensor(xtr, dtype=torch.float32)
    xv = torch.tensor(xva, dtype=torch.float32)
    at = torch.tensor(np.log(np.clip(atr, 1e-6, None))[:, None], dtype=torch.float32)
    av = torch.tensor(np.log(np.clip(ava, 1e-6, None))[:, None], dtype=torch.float32)
    yt = torch.tensor(np.log(np.clip(ytr, 1e-6, None)), dtype=torch.float32)

    class AdditiveAttentionPC(nn.Module):
        def __init__(self, steps: int) -> None:
            super().__init__()
            d = 8
            self.steps = steps
            self.token = nn.Linear(2, d)
            self.query = nn.Parameter(torch.zeros(d))
            self.score = nn.Linear(d, 1, bias=False)
            self.state = nn.Linear(d + 1, d)
            self.state_to_token = nn.Linear(d, d, bias=False)
            self.readout = nn.Linear(d + 1, 1)
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)
        def forward(self, g: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            t = torch.tanh(self.token(g))
            logits = self.score(torch.tanh(t + self.query)).squeeze(-1)
            w = torch.softmax(logits, dim=-1)
            ctx = torch.sum(t * w.unsqueeze(-1), dim=1)
            z = torch.tanh(self.state(torch.cat([ctx, a], dim=-1)))
            for _ in range(self.steps):
                z_pred = self.state_to_token(z)
                z = torch.tanh(z + 0.1 * (ctx - z_pred))
            delta = CAP * torch.tanh(self.readout(torch.cat([z, a], dim=-1)).squeeze(-1))
            return a.squeeze(-1) + delta

    class LinearResidual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.readout = nn.Linear(9, 1)
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)
        def forward(self, g: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            delta = CAP * torch.tanh(self.readout(torch.cat([g.reshape(g.shape[0], -1), a], dim=-1)).squeeze(-1))
            return a.squeeze(-1) + delta

    model: nn.Module = LinearResidual() if variant == "linear" else AdditiveAttentionPC(int(variant[-1]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-3)
    loss_fn = nn.SmoothL1Loss(beta=0.02)
    curve: list[dict[str, float]] = []
    model.train()
    for epoch in range(1, 501):
        opt.zero_grad(set_to_none=True)
        out = model(xt, at)
        loss = loss_fn(out, yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == 500:
            with torch.no_grad():
                curve.append({"epoch": epoch, "loss": float(loss.detach().cpu())})
    model.eval()
    with torch.no_grad():
        pred_tr = np.exp(model(xt, at).detach().cpu().numpy())
        pred_va = np.exp(model(xv, av).detach().cpu().numpy())
    return pred_tr, pred_va, {"epochs": 500, "curve": curve, "parameter_count": int(sum(p.numel() for p in model.parameters())), "seed": seed, "variant": variant}


def run_once(run_tag: str) -> dict[str, Any]:
    f, s, manifest = load_inputs()
    # spout_no is a contemporaneous sample field and is copied into the local
    # merged frame explicitly; it is not inferred from identifiers.
    f = f.copy()
    f["spout_no"] = s["spout_no"].to_numpy(float)
    y = s.tap_time_len.to_numpy(float)
    folds: list[dict[str, Any]] = []
    all_pred: dict[tuple[str, int], np.ndarray] = {}
    start = time.time()
    for fold_id in range(3):
        z = np.load(SNAP / "nested" / f"fold{fold_id}" / "data.npz", allow_pickle=False)
        tr = z["outer_train_idx"].astype(int)
        va = z["outer_valid_idx"].astype(int)
        xtr, xva, scaler = group_stats(f.iloc[tr], f.iloc[va])
        parent_tr = z["parent_time_inner_oof"].astype(float)
        parent_va = z["parent_time_outer_valid"].astype(float)
        if not np.isfinite(parent_tr).all() or not np.isfinite(parent_va).all():
            raise RuntimeError(f"non-finite parent anchor fold {fold_id}")
        parent_wmape = wmape(y[va], parent_va)
        fold_rec: dict[str, Any] = {"fold": fold_id, "train_rows": int(len(tr)), "valid_rows": int(len(va)), "parent_time_wmape": parent_wmape, "variants": {}}
        for variant in VARIANTS:
            vrec: dict[str, Any] = {"seeds": []}
            seed_preds = []
            for seed in SEEDS:
                p_tr, p_va, train_meta = fit_variant(xtr, xva, parent_tr, parent_va, y[tr], variant, seed)
                pred_hash = sha256_arr(p_va)
                cold_tr, cold_va, cold_meta = fit_variant(xtr, xva, parent_tr, parent_va, y[tr], variant, seed)
                cold_hash = sha256_arr(cold_va)
                cand_tr = wmape(y[tr], p_tr)
                cand_va = wmape(y[va], p_va)
                rec = {
                    "seed": seed,
                    "train_wmape": cand_tr,
                    "outer_wmape": cand_va,
                    "parent_outer_wmape": parent_wmape,
                    "reconstructed_proxy_time_delta": parent_wmape - cand_va,
                    "train_to_outer_gap": cand_va - cand_tr,
                    "prediction_sha256": pred_hash,
                    "cold_prediction_sha256": cold_hash,
                    "cold_run_prediction_hash_equal": pred_hash == cold_hash,
                    "parameter_count": train_meta["parameter_count"],
                    "curve": train_meta["curve"],
                }
                vrec["seeds"].append(rec)
                seed_preds.append(p_va)
                all_pred[(f"fold{fold_id}_{variant}", seed)] = p_va
            vrec["mean_outer_wmape"] = float(np.mean([q["outer_wmape"] for q in vrec["seeds"]]))
            vrec["mean_reconstructed_proxy_time_delta"] = float(np.mean([q["reconstructed_proxy_time_delta"] for q in vrec["seeds"]]))
            vrec["worst_fold_not_applicable_within_fold"] = None
            fold_rec["variants"][variant] = vrec
        folds.append(fold_rec)
    summary: dict[str, Any] = {"status": "completed", "run_tag": run_tag, "snapshot_id": manifest["snapshot_id"], "comparison_boundary": "reconstructed_proxy_delta_time_only", "parent": "T2_6seed_ProductTime", "official_score_read": False, "test_labels_used": False, "shared_pool_read": False, "submission_created": False, "folds": folds, "runtime_seconds": time.time() - start}
    for variant in VARIANTS:
        rows = []
        for fr in folds:
            for q in fr["variants"][variant]["seeds"]:
                rows.append(q)
        summary.setdefault("variants", {})[variant] = {
            "mean_outer_wmape": float(np.mean([q["outer_wmape"] for q in rows])),
            "mean_parent_outer_wmape": float(np.mean([q["parent_outer_wmape"] for q in rows])),
            "mean_reconstructed_proxy_time_delta": float(np.mean([q["reconstructed_proxy_time_delta"] for q in rows])),
            "all_cold_hash_equal": bool(all(q["cold_run_prediction_hash_equal"] for q in rows)),
            "worst_seed_fold_delta": float(min(q["reconstructed_proxy_time_delta"] for q in rows)),
            "max_train_to_outer_gap": float(max(q["train_to_outer_gap"] for q in rows)),
            "n_runs": len(rows),
        }
    return summary


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"status": "starting", "snapshot": str(SNAP), "output": str(OUT), "pid": os.getpid()}, ensure_ascii=False), flush=True)
    first = run_once("cold_run_1")
    (OUT / "attention_pc_proxy_v2_summary_cold1.json").write_text(json.dumps(first, ensure_ascii=False, indent=2), encoding="utf-8")
    second = run_once("cold_run_2")
    (OUT / "attention_pc_proxy_v2_summary_cold2.json").write_text(json.dumps(second, ensure_ascii=False, indent=2), encoding="utf-8")
    # Compare summary arrays and prediction hashes.  Full second-run equality is
    # the gate; metrics are diagnostic and remain proxy-only.
    report = {
        "status": "completed_cold_replay",
        "snapshot_id": first["snapshot_id"],
        "comparison_boundary": first["comparison_boundary"],
        "cold1_variants": first["variants"],
        "cold2_variants": second["variants"],
        "summary_exact_equal": first["variants"] == second["variants"],
        "no_submission": True,
        "no_official_score": True,
    }
    (OUT / "attention_pc_proxy_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "summary_exact_equal": report["summary_exact_equal"], "variants": first["variants"], "output": str(OUT)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
