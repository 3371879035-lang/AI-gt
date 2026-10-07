"""Real nested-OOF target-reparameterisation experiment; never a submission.

Requires an immutable nested parent snapshot.  Global OOF sliced into outer
train/valid is deliberately not accepted.  All reported differences are
``reconstructed_proxy_delta``, not historical T2 exact deltas.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "furnace": ["air_volume", "cold_air_press", "hot_air_press", "furnace_top_press",
                "upper_press_diff", "lower_press_diff", "total_press_diff", "air_press_ratio"],
    "thermal": ["oxygen", "hot_air_temp", "humidity", "furnace_top_temp_avg", "air_speed", "furnace_throat_temp"],
    "burden": ["coal_rate", "gas_rate", "pig", "all_quality", "consumption", "fuel_rate", "coke_rate"],
    "operation": ["spout_no"],
}
COLS = sum(GROUPS.values(), [])
MODES = ["independent_group_log_control", "shared_zero_step", "shared_one_step"]
RECIPE = {"cap": 0.06, "state_dim": 2, "epochs": 180, "patience": 30,
          "batch_size": 256, "lr": 0.002, "weight_decay": 0.01,
          "consistency_weight": 0.1, "reconstruction_weight": 0.001,
          "meta_stop_fold": 0}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrsha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def savejson(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def wmape(y, p) -> float:
    return float(np.sum(np.abs(np.asarray(y) - np.asarray(p))) / np.sum(np.abs(y)))


def safe_path(root: Path, value: str) -> Path:
    p = (root / value).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError("artifact path escapes frozen snapshot")
    return p


def load_snapshot(snapshot: Path):
    """Strict schema plus row/split/hash checks; global OOF is not a fallback."""
    manifest_path = snapshot / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("nested parent manifest.json absent")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") not in ("READY_NESTED_RESEARCH_PARENT", "READY_RECONSTRUCTED_NESTED", "READY"):
        raise ValueError("nested parent status is not ready")
    parent_label = manifest.get("research_parent_name") or manifest.get("parent_label")
    if not parent_label:
        raise ValueError("research parent name missing; historical T2 label cannot be inferred")
    if manifest.get("test_labels_used") is not False or manifest.get("shared_pool_read") is not False:
        raise ValueError("parent boundary receipts incomplete")
    artifacts = manifest.get("artifacts", {})
    if not artifacts:
        raise ValueError("snapshot artifact hash map absent")
    actual_hashes = {}
    for name, expected in artifacts.items():
        expected = expected.get("sha256") if isinstance(expected, dict) else expected
        path = safe_path(snapshot, name)
        actual = sha(path)
        if actual != expected:
            raise ValueError(f"snapshot hash mismatch: {name}")
        actual_hashes[name] = actual
    normalized_artifacts = {name.replace("\\", "/"): value for name, value in artifacts.items()}
    if "protocol.json" not in normalized_artifacts:
        raise ValueError("unhashed nested protocol")
    protocol = json.loads((snapshot / "protocol.json").read_text(encoding="utf-8"))
    protocol_folds = {int(f["outer_id"]): f for f in protocol["folds"]}
    for name in ("data/train_samples.csv", "data/train_features.csv"):
        if name not in artifacts and name.replace("/", "\\") not in artifacts:
            raise ValueError(f"unhashed source: {name}")
    samples = pd.read_csv(snapshot / "data" / "train_samples.csv")
    features = pd.read_csv(snapshot / "data" / "train_features.csv")
    if not samples.sample_id.is_unique or not features.sample_id.is_unique:
        raise ValueError("duplicate sample id")
    if set(samples.sample_id) != set(features.sample_id):
        raise ValueError("sample/feature ID mismatch")
    df = samples.merge(features, on="sample_id", how="left", sort=False, validate="one_to_one")
    if df.sample_id.tolist() != samples.sample_id.tolist():
        raise ValueError("row order changed")
    x = df[COLS].to_numpy(np.float64)
    y = df[["tap_iron", "tap_time_len"]].to_numpy(np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError("non-finite input or non-positive target")
    n = len(df)
    folds = []
    outer_seen = np.zeros(n, np.int8)
    fold_list = manifest.get("folds", [])
    if isinstance(fold_list, dict):
        fold_list = [dict(v, name=k) for k, v in fold_list.items()]
    if len(fold_list) != 3:
        raise ValueError("exactly three outer folds required")
    for entry in fold_list:
        if isinstance(entry, str):
            raise ValueError("nested fold receipts missing")
        name = entry["name"]
        rel = entry["path"]
        if rel not in artifacts and rel.replace("/", "\\") not in artifacts:
            raise ValueError("unhashed nested fold")
        with np.load(safe_path(snapshot, rel), allow_pickle=False) as z:
            required = ["outer_train_idx", "outer_valid_idx", "inner_fold_ids",
                        "parent_time_inner_oof", "parent_time_outer_valid", "parent_iron_outer_valid"]
            if not all(k in z.files for k in required):
                raise ValueError(f"missing nested keys in {name}: {z.files}")
            f = {k: np.array(z[k]) for k in z.files}
        tr, va = f["outer_train_idx"], f["outer_valid_idx"]
        if tr.dtype.kind not in "iu" or va.dtype.kind not in "iu":
            raise ValueError("non-integer indices")
        if len(np.unique(tr)) != len(tr) or len(np.unique(va)) != len(va):
            raise ValueError("duplicate fold index")
        if np.intersect1d(tr, va).size or not np.array_equal(np.sort(np.r_[tr, va]), np.arange(n)):
            raise ValueError("outer fold overlap or incomplete coverage")
        outer_seen[va] += 1
        inner_ids = f["inner_fold_ids"]
        if inner_ids.shape != (len(tr),) or set(np.unique(inner_ids)) != {0, 1, 2}:
            raise ValueError("invalid inner-fold IDs")
        for key, size in [("parent_time_inner_oof", len(tr)), ("parent_time_outer_valid", len(va))]:
            a = f[key]
            if a.shape != (size,) or not np.isfinite(a).all() or np.any(a <= 0):
                raise ValueError(f"invalid {name}/{key}")
        # The sealed proxy intentionally has no Iron OOF.  Exclude this column
        # from evaluation and all saved predictions instead of inventing scores.
        if f["parent_iron_outer_valid"].shape != (len(va),):
            raise ValueError("invalid Iron placeholder shape")
        if not manifest.get("iron_not_required_time_only"):
            raise ValueError("Time-only boundary policy absent")
        outer_id = int(name.removeprefix("fold"))
        proto = protocol_folds[outer_id]
        if not np.array_equal(tr, np.asarray(proto["outer_train"], dtype=np.int64)) or not np.array_equal(va, np.asarray(proto["outer_valid"], dtype=np.int64)):
            raise ValueError("fold indices differ from pinned protocol")
        receipt_rel = f"nested/{name}/receipt.json"
        if receipt_rel not in normalized_artifacts:
            raise ValueError("unhashed fold receipt")
        pinned_receipt = json.loads((snapshot / receipt_rel).read_text(encoding="utf-8"))
        if pinned_receipt.get("evaluation_labels_used") is not False:
            raise ValueError("parent evaluation-label receipt invalid")
        for key, value in [("outer_train_index_sha256", tr), ("outer_valid_index_sha256", va), ("inner_fold_ids_sha256", inner_ids), ("parent_time_inner_oof_sha256", f["parent_time_inner_oof"]), ("parent_time_outer_valid_sha256", f["parent_time_outer_valid"])]:
            if pinned_receipt[key] != arrsha(value):
                raise ValueError(f"receipt hash mismatch: {key}")
        receipts = entry.get("inner_receipts", [])
        if len(receipts) != 3:
            raise ValueError("inner fit/valid receipts absent")
        for receipt in receipts:
            j = int(receipt["inner_fold"])
            fit = np.asarray(receipt["train_idx"], dtype=np.int64)
            valid = np.asarray(receipt["valid_idx"], dtype=np.int64)
            if not np.array_equal(np.sort(fit), np.sort(tr[inner_ids != j])):
                raise ValueError("inner fit indices do not exclude inner validation")
            if not np.array_equal(np.sort(valid), np.sort(tr[inner_ids == j])):
                raise ValueError("inner valid receipt does not match OOF positions")
            if np.intersect1d(fit, va).size or np.intersect1d(valid, va).size:
                raise ValueError("outer validation entered nested fit")
            proto_inner = next(p for p in proto["inner"] if int(p["inner_id"]) == j)
            if not np.array_equal(fit, np.asarray(proto_inner["train_global"], dtype=np.int64)) or not np.array_equal(valid, np.asarray(proto_inner["valid_global"], dtype=np.int64)):
                raise ValueError("inner indices differ from pinned protocol")
            inner_receipt = next(p for p in pinned_receipt["inner"] if int(p["inner_id"]) == j)
            if inner_receipt["train_global_index_sha256"] != arrsha(fit) or inner_receipt["valid_global_index_sha256"] != arrsha(valid):
                raise ValueError("inner index receipt hash mismatch")
            if any(h != arrsha(fit) for h in inner_receipt["member_fit_index_sha256"].values()):
                raise ValueError("member fit indices differ from inner training")
        f["name"] = name
        folds.append(f)
    if not np.all(outer_seen == 1):
        raise ValueError("outer OOF rows not covered exactly once")
    return df, x, y, folds, manifest, actual_hashes, parent_label


class GroupScaler:
    def fit(self, x):
        self.med = np.median(x, axis=0)
        scale = np.median(np.abs(x - self.med), axis=0) * 1.4826
        scale = np.where(scale > 1e-8, scale, np.std(x, axis=0))
        self.scale = np.where(scale > 1e-8, scale, 1.0)
        return self

    def transform(self, x):
        z = np.clip((x - self.med) / self.scale, -8, 8)
        parts, begin = [], 0
        for group in GROUPS.values():
            a = z[:, begin:begin + len(group)]
            parts.extend([a.mean(1), np.sqrt((a * a).mean(1))])
            begin += len(group)
        return np.column_stack(parts).astype(np.float32)


class SharedTargetState(nn.Module):
    """Couple log-ratio and relative-ratio coordinates in a two-state bottleneck."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "independent_group_log_control":
            self.group_encoders = nn.ModuleList([nn.Sequential(nn.Linear(2, 2), nn.Tanh()) for _ in range(4)])
            self.head = nn.Linear(8, 1)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        else:
            self.encoder = nn.Linear(8, 2)
            self.decoder = nn.Linear(2, 8)
            self.log_head = nn.Linear(2, 1)
            self.relative_head = nn.Linear(2, 1)
            for head in (self.log_head, self.relative_head):
                nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)

    def forward(self, groups, parent):
        cap = RECIPE["cap"]
        if self.mode == "independent_group_log_control":
            states = torch.cat([enc(groups[:, 2*j:2*j+2]) for j, enc in enumerate(self.group_encoders)], dim=1)
            log_delta = cap * torch.tanh(self.head(states).squeeze(1) / cap)
            return parent * torch.exp(log_delta), groups.new_zeros(()), groups.new_zeros(())
        state = torch.tanh(self.encoder(groups))
        if self.mode == "shared_one_step":
            # The state update uses visible group reconstruction only.  No labels
            # or errors against true Time are available on this inference path.
            innovation = groups - self.decoder(state)
            state = torch.tanh(state + 0.1 * torch.tanh(innovation @ self.decoder.weight))
        reconstruction = self.decoder(state)
        log_delta = cap * torch.tanh(self.log_head(state).squeeze(1) / cap)
        rel_delta = cap * torch.tanh(self.relative_head(state).squeeze(1) / cap)
        projected = 0.5 * (log_delta + torch.log1p(rel_delta))
        consistency = (torch.expm1(log_delta) - rel_delta).square().mean()
        reconstruction_loss = (reconstruction - groups).square().mean()
        return parent * torch.exp(projected), consistency, reconstruction_loss


def run_fit(mode, gx, parent, target, seed, epochs, stop=None):
    torch.manual_seed(seed)
    model = SharedTargetState(mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    tx = torch.tensor(gx); tp = torch.tensor(parent, dtype=torch.float32); ty = torch.tensor(target, dtype=torch.float32)
    scale = ty.mean()
    curves, best_epoch, best_value = [], epochs, float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(gx), generator=generator)
        for ids in permutation.split(RECIPE["batch_size"]):
            pred, consistency, reconstruction = model(tx[ids], tp[ids])
            loss = (pred - ty[ids]).abs().mean() / scale
            loss = loss + RECIPE["consistency_weight"] * consistency + RECIPE["reconstruction_weight"] * reconstruction
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if stop is not None and (epoch % 5 == 0 or epoch == 1):
            model.eval()
            with torch.no_grad():
                p = model(torch.tensor(stop[0]), torch.tensor(stop[1], dtype=torch.float32))[0].numpy()
                ptrain = model(tx, tp)[0].numpy()
            value = wmape(stop[2], p)
            curves.append({"epoch": epoch, "inner_train_time_wmape": wmape(target, ptrain), "inner_validation_time_wmape": value})
            if value < best_value - 1e-9:
                best_value, best_epoch = value, epoch
            elif epoch - best_epoch >= RECIPE["patience"]:
                break
    model.eval()
    return model, best_epoch, curves


def execute(snapshot: Path, output: Path, seeds):
    if output.exists():
        raise FileExistsError("independent output directory already exists; choose a new --output")
    output.mkdir(parents=True)
    source_hash = sha(Path(__file__))
    common = {"candidate": "TRS-PROXY-0001", "historical_T2_exact": False,
              "comparison_type": "reconstructed_proxy_delta", "submission_created": False,
              "shared_pool_read": False, "official_scores_read": False, "test_labels_used": False}
    try:
        df, x, y, folds, manifest, hashes, parent_label = load_snapshot(snapshot)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        savejson(output / "feedback.json", {**common, "status": "blocked_nested_parent_contract", "reason": str(exc), "metrics": None})
        savejson(output / "curve.json", {"status": "not_run", "curves": []})
        savejson(output / "required_nested_schema.json", REQUIRED_SCHEMA)
        return 2
    savejson(output / "proposal.json", {**common, "status": "running", "parent": parent_label,
        "snapshot": str(snapshot), "snapshot_manifest_sha256": sha(snapshot / "manifest.json"),
        "snapshot_artifacts": hashes, "source_sha256": source_hash, "seeds": seeds,
        "recipe": RECIPE, "controls": MODES, "legal_groups": GROUPS,
        "primary_edit": "two-dimensional shared state couples log-ratio and relative-ratio target coordinates",
        "selection": "inner meta fold early stopping; outer observed only after fixed-epoch refit"})
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    all_records, all_curves, pred_hashes = [], [], {}
    started = time.time()
    for seed in seeds:
        for mode in MODES:
            predictions = np.full(len(df), np.nan)
            for fold in folds:
                tr, va = fold["outer_train_idx"], fold["outer_valid_idx"]
                ip = fold["parent_time_inner_oof"]; vp = fold["parent_time_outer_valid"]
                mask = fold["inner_fold_ids"] != RECIPE["meta_stop_fold"]
                scaler = GroupScaler().fit(x[tr][mask])
                gx = scaler.transform(x[tr])
                model, epochs, curves = run_fit(mode, gx[mask], ip[mask], y[tr, 1][mask], seed,
                    RECIPE["epochs"], stop=(gx[~mask], ip[~mask], y[tr, 1][~mask]))
                # Refit from the same initialization on all outer-train rows for
                # the epoch count chosen using only those rows, then see outer.
                scaler = GroupScaler().fit(x[tr]); gtr = scaler.transform(x[tr]); gva = scaler.transform(x[va])
                model, _, _ = run_fit(mode, gtr, ip, y[tr, 1], seed, epochs)
                with torch.no_grad():
                    time_pred = model(torch.tensor(gva), torch.tensor(vp, dtype=torch.float32))[0].numpy().astype(float)
                    train_pred = model(torch.tensor(gtr), torch.tensor(ip, dtype=torch.float32))[0].numpy().astype(float)
                if not np.isfinite(time_pred).all() or np.any(time_pred <= 0):
                    raise ValueError("invalid candidate predictions")
                predictions[va] = time_pred
                baseline = wmape(y[va, 1], vp); candidate = wmape(y[va, 1], time_pred)
                record = {"seed": seed, "mode": mode, "fold": fold["name"], "selected_epochs": epochs,
                    "parent_time_wmape": baseline, "candidate_time_wmape": candidate,
                    "reconstructed_proxy_delta": baseline - candidate,
                    "inner_oof_training_time_wmape": wmape(y[tr, 1], train_pred),
                    "train_outer_gap": candidate - wmape(y[tr, 1], train_pred),
                    "iron_evaluated": False, "time_only": True, "outer_labels_used_for_fitting_or_stopping": False,
                    "parameters": sum(p.numel() for p in model.parameters())}
                all_records.append(record)
                all_curves.append({"seed": seed, "mode": mode, "fold": fold["name"], "curve": curves})
                print(json.dumps(record), flush=True)
            if not np.isfinite(predictions).all():
                raise ValueError("OOF coverage failure")
            outp = output / f"pred_{mode}_{seed}.npz"
            np.savez_compressed(outp, sample_id=df.sample_id.to_numpy(dtype=str), time_pred=predictions)
            pred_hashes[outp.name] = sha(outp)
    summaries = []
    for mode in MODES:
        rows = [r for r in all_records if r["mode"] == mode]
        summaries.append({"mode": mode, "mean_reconstructed_proxy_delta": float(np.mean([r["reconstructed_proxy_delta"] for r in rows])),
                          "worst_reconstructed_proxy_delta": min(r["reconstructed_proxy_delta"] for r in rows),
                          "positive_fold_seed_pairs": sum(r["reconstructed_proxy_delta"] > 0 for r in rows), "pairs": len(rows)})
    savejson(output / "curve.json", {"status": "trained", "curves": all_curves})
    savejson(output / "feedback.json", {**common, "status": "trained_research_proxy_only", "parent": parent_label,
        "folds": all_records, "summaries": summaries, "prediction_sha256": pred_hashes,
        "runtime_seconds": time.time() - started, "cold_replay_verified": False, "promotion_status": "not_eligible_pending_cold_replay_and_review"})
    return 0


REQUIRED_SCHEMA = {
    "manifest.json": {"status": "READY_NESTED_RESEARCH_PARENT", "research_parent_name": "explicit_research_proxy_name",
        "test_labels_used": False, "shared_pool_read": False, "artifacts": {"relative/path": "sha256"},
        "folds": [{"name": "fold0", "path": "nested/fold0/data.npz", "inner_receipts": [{"inner_fold": 0, "train_idx": "global indices", "valid_idx": "global indices"}]}]},
    "data": ["train_samples.csv", "train_features.csv"],
    "nested_fold_npz": {"outer_train_idx": "int64[ntrain] global indices", "outer_valid_idx": "int64[nvalid] global indices",
        "inner_fold_ids": "int8[ntrain], aligned with outer_train_idx", "parent_time_inner_oof": "float64[ntrain], excludes row and outer-valid labels",
        "parent_time_outer_valid": "float64[nvalid], trained only on outer-train", "parent_iron_outer_valid": "float64[nvalid] NaN placeholder; excluded from Time-only output and metrics"},
    "all_outer_valid_indices": "each source row exactly once; three folds", "global_OOF_slice_fallback": False,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, default=ROOT / "snapshots" / "research_parent_nested_20260930_1")
    parser.add_argument("--output", type=Path, default=ROOT / "target_reparam_proxy")
    parser.add_argument("--seeds", type=int, nargs="+", default=[261301, 261302])
    args = parser.parse_args()
    raise SystemExit(execute(args.snapshot.resolve(), args.output.resolve(), args.seeds))
