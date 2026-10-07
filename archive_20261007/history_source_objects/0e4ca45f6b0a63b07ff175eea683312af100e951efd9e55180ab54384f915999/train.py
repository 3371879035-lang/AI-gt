"""Nested-only structural Time study against a reconstructed T2 proxy.

No historical T2 exact OOF or deployment improvement is claimed.  Parent
features for every outer-training row must be generated inside that outer
training partition.  A global OOF matrix is explicitly insufficient.
"""
from __future__ import annotations

import os
os.environ["PYTHONHASHSEED"] = "0"
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SEEDS = [261201, 261202]
EPOCHS = 120
REQUIRED = [
    "outer_train_idx", "outer_valid_idx", "inner_fold_ids",
    "parent_time_inner_oof", "member_time_inner_oof", "anchor_time_inner_oof",
    "parent_time_outer_valid", "member_time_outer_valid", "anchor_time_outer_valid",
    "parent_iron_outer_valid",
]


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arrhash(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def wma(y, pred):
    return float(np.abs(y - pred).sum() / y.sum())


def state(expert, anchor):
    logs = np.log(expert)
    center = np.median(logs, axis=1, keepdims=True)
    dev = logs - center
    return np.column_stack([
        dev, center, np.median(np.abs(dev), axis=1),
        np.quantile(logs, .9, axis=1) - np.quantile(logs, .1, axis=1),
        np.sqrt(np.mean((dev[:, :, None] - dev[:, None, :]) ** 2, axis=(1, 2))),
        center[:, 0] - np.log(anchor), np.sqrt(np.mean(dev ** 2, axis=1)),
    ])


def nested_audit(snapshot):
    """Verify identities, arrays and nested split isolation before fitting."""
    manifest_path = snapshot / "manifest.json"
    if not manifest_path.is_file():
        manifest_path = snapshot / "nested" / "manifest.json"
    if not manifest_path.is_file():
        manifest_path = snapshot / "snapshot_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("nested immutable manifest missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = {p.replace("\\", "/"): h for p, h in manifest.get("artifacts", {}).items()}
    if not artifacts:
        raise ValueError("nested manifest has no artifact hashes")
    for rel, expected in artifacts.items():
        p = snapshot / rel
        digest = expected.get("sha256") if isinstance(expected, dict) else expected
        if not p.is_file() or filehash(p) != digest:
            raise ValueError(f"nested manifest mismatch: {rel}")
    samples = pd.read_csv(snapshot / "data" / "train_samples.csv")
    if not samples.sample_id.is_unique:
        raise ValueError("duplicate train sample ids")
    n = len(samples)
    coverage = np.zeros(n, int)
    folds, checks = [], []
    for f in range(3):
        path = snapshot / "nested" / f"fold{f}" / "data.npz"
        if str(path.relative_to(snapshot)).replace("\\", "/") not in artifacts:
            raise ValueError("fold NPZ is not pinned by manifest")
        with np.load(path, allow_pickle=False) as z:
            if any(k not in z.files for k in REQUIRED):
                raise ValueError(f"missing nested keys: {path}")
            d = {k: np.asarray(z[k]) for k in REQUIRED}
        tr, va = d["outer_train_idx"].astype(int), d["outer_valid_idx"].astype(int)
        if len(np.unique(tr)) != len(tr) or len(np.unique(va)) != len(va):
            raise ValueError("duplicate fold indices")
        if np.intersect1d(tr, va).size or not np.array_equal(np.sort(np.r_[tr, va]), np.arange(n)):
            raise ValueError("outer split overlap/incomplete")
        coverage[va] += 1
        inner = d["inner_fold_ids"]
        if inner.shape != (len(tr),) or len(np.unique(inner)) < 2 or (inner < 0).any():
            raise ValueError("inner OOF ids incomplete")
        for side, ids in [("inner_oof", tr), ("outer_valid", va)]:
            for kind in ["parent_time", "anchor_time"]:
                a = d[f"{kind}_{side}"]
                if a.shape != (len(ids),) or not np.isfinite(a).all() or (a <= 0).any():
                    raise ValueError(f"invalid {kind}_{side}")
            a = d[f"member_time_{side}"]
            if a.shape != (len(ids), 6) or not np.isfinite(a).all() or (a <= 0).any():
                raise ValueError("invalid expert state")
        if d["parent_iron_outer_valid"].shape != (len(va),):
            raise ValueError("invalid inherited iron")
        folds.append(d)
        checks.append({"fold": f, "outer_train_rows": len(tr), "outer_valid_rows": len(va),
                       "outer_train_sha256": arrhash(tr), "outer_valid_sha256": arrhash(va),
                       "inner_fold_ids_sha256": arrhash(inner), "npz_sha256": filehash(path)})
    if not (coverage == 1).all():
        raise ValueError("outer folds do not cover once")
    # The builder must supply per-inner-fold train/evaluation identities.
    # Shape and an OOF filename alone are not sufficient leakage evidence.
    provenance = snapshot / "protocol.json"
    if not provenance.is_file():
        raise ValueError("protocol.json missing; outer exclusion unproven")
    provenance_rel = "protocol.json"
    if provenance_rel not in artifacts:
        raise ValueError("nested provenance is not manifest-pinned")
    records = json.loads(provenance.read_text(encoding="utf-8"))
    records = records["folds"] if isinstance(records, dict) else records
    for f, d in enumerate(folds):
        record = records[str(f)] if isinstance(records, dict) else records[f]
        inner_records = record["inner"]
        tr, va, inner = d["outer_train_idx"], d["outer_valid_idx"], d["inner_fold_ids"]
        for r in inner_records:
            ix = int(r["inner_id"])
            fitted = np.asarray(r["train_global"], int)
            held = np.asarray(r["valid_global"], int)
            if np.intersect1d(fitted, va).size or np.intersect1d(held, va).size or np.intersect1d(fitted, held).size:
                raise ValueError("nested parent leakage")
            if not np.array_equal(np.sort(held), np.sort(tr[inner == ix])):
                raise ValueError("inner heldout provenance mismatch")
            if not np.array_equal(np.sort(fitted), np.sort(tr[inner != ix])):
                raise ValueError("inner fitted provenance mismatch")
        receipt_rel = f"nested/fold{f}/receipt.json"
        if receipt_rel not in artifacts:
            raise ValueError("nested receipt not manifest-pinned")
        receipt = json.loads((snapshot / receipt_rel).read_text(encoding="utf-8"))
        if receipt["evaluation_labels_used"]:
            raise ValueError("nested fitting consumed evaluation labels")
        for r in receipt["inner"]:
            iid = int(r["inner_id"])
            fitted = np.ascontiguousarray(tr[inner != iid], dtype=np.int64)
            held = np.ascontiguousarray(tr[inner == iid], dtype=np.int64)
            fh, vh = hashlib.sha256(fitted.tobytes()).hexdigest(), hashlib.sha256(held.tobytes()).hexdigest()
            if r["train_global_index_sha256"] != fh or r["valid_global_index_sha256"] != vh:
                raise ValueError("nested fit/eval receipt mismatch")
            if len(r["member_fit_index_sha256"]) != 7 or any(x != fh for x in r["member_fit_index_sha256"].values()):
                raise ValueError("nested expert fit receipt mismatch")
    return samples, folds, {"snapshot": str(snapshot), "manifest_sha256": filehash(manifest_path),
        "verified_artifacts": len(artifacts), "folds": checks,
        "nested_provenance_verified": True, "global_oof_as_meta_training": False}


class DisagreementState(nn.Module):
    def __init__(self, dim, mode):
        super().__init__()
        self.mode = mode
        self.fast = nn.Linear(dim, 4)
        self.slow = nn.Linear(dim + 4, 4)
        self.readout = nn.Linear(8, 1)
        self.scale = nn.Linear(8, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        nn.init.zeros_(self.scale.weight)
        nn.init.constant_(self.scale.bias, -1.0)

    def forward(self, x, anchor, steps=None):
        fast = torch.tanh(self.fast(x))
        slow = torch.tanh(self.slow(torch.cat([x, fast], 1)))
        latent = torch.cat([fast, slow], 1)
        sigma = .005 + .1 * torch.nn.functional.softplus(self.scale(latent).squeeze(1))
        use_update = self.mode == "state_one_update" if steps is None else steps > 0
        if use_update:
            fast = torch.tanh(fast + .2 * (slow - fast) / (1 + sigma[:, None] / .04))
        latent = torch.cat([fast, slow], 1)
        delta = .06 * torch.tanh(self.readout(latent).squeeze(1))
        return anchor * torch.exp(delta), sigma


class LinearControl(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mean = nn.Linear(dim, 1)
        self.scale = nn.Linear(dim, 1)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        nn.init.zeros_(self.scale.weight)
        nn.init.constant_(self.scale.bias, -1.0)

    def forward(self, x, anchor, steps=None):
        sigma = .005 + .1 * torch.nn.functional.softplus(self.scale(x).squeeze(1))
        return anchor * torch.exp(.06 * torch.tanh(self.mean(x).squeeze(1))), sigma


def train_one(xtr, xva, ptr, pva, ytr, seed, mode, dest):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    mu, sd = xtr.mean(0), xtr.std(0)
    sd = np.where(sd > 1e-8, sd, 1.)
    tx = torch.tensor((xtr - mu) / sd, dtype=torch.float32)
    vx = torch.tensor((xva - mu) / sd, dtype=torch.float32)
    tp = torch.tensor(ptr, dtype=torch.float32)
    vp = torch.tensor(pva, dtype=torch.float32)
    ty = torch.tensor(ytr, dtype=torch.float32)
    model = LinearControl(tx.shape[1]) if mode == "linear_control" else DisagreementState(tx.shape[1], mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    curve = []
    rng = np.random.default_rng(seed)
    def measure(epoch):
        model.eval()
        with torch.no_grad():
            pred, sigma = model(tx, tp)
        curve.append({"epoch": epoch, "train_wmape": wma(ytr, pred.numpy()),
                      "mean_scale": float(sigma.mean()), "max_abs_log_delta": float(torch.abs(torch.log(pred / tp)).max())})
    measure(0)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for part in np.array_split(rng.permutation(len(tx)), int(np.ceil(len(tx) / 256))):
            pred, sigma = model(tx[part], tp[part])
            raw_loss = torch.abs(pred - ty[part]).mean() / ty.mean()
            log_error = torch.abs(torch.log(pred) - torch.log(ty[part]))
            auxiliary = (log_error / sigma + torch.log(sigma)).mean()
            loss = raw_loss + .01 * auxiliary
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite train loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        if epoch % 10 == 0:
            measure(epoch)
    model.eval()
    with torch.no_grad():
        train, _ = model(tx, tp)
        valid, sigma = model(vx, vp)
        zero, _ = model(vx, vp, steps=0)
    dest.mkdir(parents=True, exist_ok=False)
    torch.save({"model_state": model.state_dict(), "scaler_mean": mu.tolist(), "scaler_scale": sd.tolist(), "mode": mode}, dest / "model.pt")
    np.savez_compressed(dest / "predictions.npz", train_time=train.numpy(), valid_time=valid.numpy(),
                        trained_model_zero_step_valid=zero.numpy(), scale_valid=sigma.numpy())
    write(dest / "curve.json", curve)
    return valid.numpy().astype(float), zero.numpy().astype(float), {
        "seed": seed, "mode": mode, "epochs": EPOCHS,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "train_wmape": wma(ytr, train.numpy()), "train_parent_wmape": wma(ytr, ptr),
        "valid_prediction_sha256": arrhash(valid.numpy()), "model_sha256": filehash(dest / "model.pt"),
        "curve": str(dest / "curve.json"), "external_labels_used_for_optimization": False,
        "early_stopping": "none; budget fixed before outer evaluation",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "run1")
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.out.exists():
        raise FileExistsError("output exists; choose a new independent run directory")
    args.out.mkdir(parents=True)
    try:
        samples, folds, audit = nested_audit(args.snapshot.resolve())
    except Exception as exc:
        write(args.out / "feedback.json", {"status": "blocked_nested_provenance", "reason": str(exc), "metrics": None})
        raise
    write(args.out / "input_audit.json", audit)
    proposal = {"family": "t2_structured_disagreement_heteroscedastic_state", "comparison": "reconstructed_proxy_delta",
        "not_historical_T2_exact_OOF": True, "seeds": SEEDS, "epochs_fixed": EPOCHS,
        "source_sha256": filehash(__file__), "python": sys.executable,
        "runtime": {"numpy": np.__version__, "torch": torch.__version__, "torch_threads": torch.get_num_threads()},
        "controls": ["parent", "linear_control", "state_zero_update", "state_one_update"],
        "primary_edit": "learned precision damps a fast/slow disagreement-state innovation",
        "submission_forbidden": True, "iron": "not evaluated; nested source is Time-only; no Iron predictions emitted",
        "official_scores_read": False, "test_labels_used": False, "shared_pool_read": False}
    write(args.out / "proposal.json", proposal)
    if args.audit_only:
        print("AUDIT_OK", len(samples), flush=True)
        return
    started = time.time()
    results, predictions = [], {}
    y = samples.tap_time_len.to_numpy(float)
    for f, d in enumerate(folds):
        tr, va = d["outer_train_idx"].astype(int), d["outer_valid_idx"].astype(int)
        xtr = state(d["member_time_inner_oof"], d["parent_time_inner_oof"])
        xva = state(d["member_time_outer_valid"], d["parent_time_outer_valid"])
        ptr, pva = d["parent_time_inner_oof"], d["parent_time_outer_valid"]
        for seed in SEEDS:
            for mode in ["linear_control", "state_zero_update", "state_one_update"]:
                dest = args.out / f"fold{f}" / f"{mode}_{seed}"
                pred, zero, record = train_one(xtr, xva, ptr, pva, y[tr], seed, mode, dest)
                record.update(fold=f, parent_outer_wmape=wma(y[va], pva), candidate_outer_wmape=wma(y[va], pred),
                    reconstructed_proxy_delta=wma(y[va], pva) - wma(y[va], pred),
                    trained_model_zero_step_delta=wma(y[va], pva) - wma(y[va], zero),
                    train_outer_gap=wma(y[va], pred) - record["train_wmape"])
                write(dest / "metrics.json", record)
                results.append(record)
                predictions.setdefault((mode, seed), np.full(len(y), np.nan))[va] = pred
                print("DONE", f, seed, mode, record["reconstructed_proxy_delta"], flush=True)
    summaries = []
    parent = np.full(len(y), np.nan)
    for d in folds:
        va = d["outer_valid_idx"].astype(int)
        parent[va] = d["parent_time_outer_valid"]
    for (mode, seed), pred in predictions.items():
        rows = [r for r in results if r["mode"] == mode and r["seed"] == seed]
        summaries.append({"mode": mode, "seed": seed, "parent_wmape": wma(y, parent), "candidate_wmape": wma(y, pred),
            "reconstructed_proxy_delta": wma(y, parent) - wma(y, pred),
            "fold_deltas": [r["reconstructed_proxy_delta"] for r in rows],
            "prediction_sha256": arrhash(pred)})
        np.savez_compressed(args.out / f"oof_{mode}_{seed}.npz", time=pred)
    write(args.out / "feedback.json", {"status": "trained_reconstructed_proxy_diagnostic", "summaries": summaries,
        "runtime_seconds": time.time() - started, "all_results": results, "comparison": "reconstructed_proxy_delta",
        "nested_leakage_audit_passed": True, "not_historical_T2_exact_OOF": True,
        "promotable": False, "promotion_reason": "requires cold replay, source review and frozen deployment compatibility; no submission produced"})
    print("COMPLETE", json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
