"""Nested-OOF E235 token builder and anchored cross-attention head.

Default mode is provenance/mask checking only.  ``--build-oof`` is the only
operation that fits models, and it calls the recorded ``distribution.py``
source on fit rows only; saved warm weights are deliberately never opened.
The outer-valid scorer is intentionally not part of this source-only package.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path(r"D:\AI+钢铁2\research\20261002_until22\data\dataset.npz")
WARM = Path(r"D:\AI+钢铁2\research\20261002_until22\data\warm_experts")
MANIFEST = WARM / "dev0" / "manifest.json"
DIST = WARM / "source" / "distribution.py"
CAPS = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\gpu_ctes_inputs")
SEED = 20261005
WORKERS = 10
THREADS_PER_WORKER = 2


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(repr((a.dtype.str, a.shape)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def import_distribution():
    spec = importlib.util.spec_from_file_location("e235_distribution_v5", DIST)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import bound distribution source")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_dataset(path: Path = DATA):
    z = np.load(path, allow_pickle=False)
    required = {"X", "y", "ids", "names", "target_names"}
    missing = required - set(z.files)
    if missing:
        raise ValueError(f"dataset missing arrays: {sorted(missing)}")
    X = np.asarray(z["X"], dtype=np.float64)
    y = np.asarray(z["y"], dtype=np.float64)
    names = [str(x) for x in z["names"].tolist()]
    if X.ndim != 2 or y.shape != (len(X), 2) or len(set(names)) != len(names):
        raise ValueError("dataset shape/name contract failed")
    if not np.isfinite(X).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("dataset contains nonfinite/nonpositive values")
    return X, y, names


def load_expert_entries(manifest: Path = MANIFEST):
    j = json.loads(manifest.read_text(encoding="utf-8"))
    entries = j.get("selection", {}).get("entries", [])
    if len(entries) != 13:
        raise ValueError(f"expected exactly 13 selected experts, got {len(entries)}")
    out = []
    source_hashes = set()
    for entry in entries:
        meta = Path(entry["metadata_path"])
        if not meta.exists():
            # The manifest records Windows provenance paths.  On the verified
            # Linux host the same warm root may be mounted elsewhere; resolve
            # the immutable weight-directory identity without opening weights.
            checkpoint = Path(entry.get("checkpoint_path", ""))
            candidate = WARM / "weights" / checkpoint.parent.name / "MODEL.json"
            if candidate.exists():
                meta = candidate
        if not meta.exists():
            raise FileNotFoundError(f"expert metadata unavailable: {entry['member_id']}")
        m = json.loads(meta.read_text(encoding="utf-8"))
        job = m.get("job", {})
        recipe = job.get("recipe")
        if not isinstance(recipe, dict):
            raise ValueError(f"missing recorded recipe for {entry['member_id']}")
        if m.get("evaluation_labels_used", True):
            raise ValueError(f"expert metadata admits evaluation labels: {entry['member_id']}")
        if m.get("source_sha256") != sha256(DIST):
            raise ValueError(f"expert source mismatch: {entry['member_id']}")
        source_hashes.add(m["source_sha256"])
        # The checkpoint path is retained only for provenance.  It is never loaded.
        out.append({"member_id": entry["member_id"], "recipe": recipe,
                    "seed": int(job.get("seed", 260927)),
                    "identity": m.get("identity"),
                    "checkpoint_path": entry.get("checkpoint_path"),
                    "source_sha256": m["source_sha256"]})
    if source_hashes != {sha256(DIST)}:
        raise ValueError("selected experts do not share the bound source")
    return out


def validate_outer_masks(ti: Iterable[int], vi: Iterable[int], n: int) -> None:
    ti, vi = set(map(int, ti)), set(map(int, vi))
    # The official-fit capsule intentionally excludes the physical query rows,
    # so the two masks need not cover every row of dataset.npz.  They must be a
    # disjoint nonempty subset of the official training rows and contain no
    # out-of-range identities.
    if ti & vi or not ti or not vi or any(i < 0 or i >= n for i in ti | vi):
        raise ValueError("outer mask is not a disjoint in-range cover")


def nested_parts(outer_train: np.ndarray, seed: int = SEED) -> list[np.ndarray]:
    ids = np.asarray(outer_train, dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("outer train rows are not unique")
    shuffled = ids.copy()
    np.random.default_rng(seed).shuffle(shuffled)
    parts = [np.asarray(p, dtype=np.int64) for p in np.array_split(shuffled, 3)]
    if not parts or any(len(p) == 0 for p in parts):
        raise ValueError("nested partition is empty")
    seen = np.concatenate(parts)
    if len(np.unique(seen)) != len(ids) or set(seen) != set(ids):
        raise ValueError("nested OOF partitions do not cover outer train exactly once")
    return parts


def build_time_oof_tokens(X: np.ndarray, y: np.ndarray, outer_train: np.ndarray,
                          entries: list[dict], names: list[str], seed: int):
    """Refit all 13 experts on complementary rows and fill each held row once."""
    distribution = import_distribution()
    parts = nested_parts(outer_train, seed)
    tokens = np.full((len(outer_train), len(entries)), np.nan, dtype=np.float64)
    row_to_pos = {int(row): pos for pos, row in enumerate(outer_train)}
    for part_id, held in enumerate(parts):
        held_set = set(map(int, held))
        fit = np.asarray([r for r in outer_train if int(r) not in held_set], dtype=np.int64)
        for expert_id, entry in enumerate(entries):
            pred, meta = distribution.fit_predict(
                entry["recipe"], X[fit], y[fit], X[held],
                seed=int(entry["seed"]) + 1000 * part_id + expert_id,
                feature_names=names,
            )
            if meta.get("evaluation_labels_used", True) or meta.get("evaluation_features_used_for_fitting", True):
                raise ValueError("expert evaluation leakage flag is set")
            values = np.asarray(pred[:, 1], dtype=np.float64)
            if values.shape != (len(held),) or not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError("invalid nested OOF expert output")
            for row, value in zip(held, values):
                tokens[row_to_pos[int(row)], expert_id] = value
    if not np.isfinite(tokens).all():
        raise ValueError("nested OOF token matrix has unfilled rows")
    return tokens, parts


def build_time_full_tokens(X: np.ndarray, y: np.ndarray, outer_train: np.ndarray,
                           outer_valid: np.ndarray, entries: list[dict], names: list[str]):
    """Fit each expert on all outer-train rows and predict outer-valid rows."""
    distribution = import_distribution()
    result = np.empty((len(outer_valid), len(entries)), dtype=np.float64)
    for expert_id, entry in enumerate(entries):
        pred, meta = distribution.fit_predict(
            entry["recipe"], X[outer_train], y[outer_train], X[outer_valid],
            seed=int(entry["seed"]) + 9000 + expert_id, feature_names=names)
        if meta.get("evaluation_labels_used", True) or meta.get("evaluation_features_used_for_fitting", True):
            raise ValueError("expert evaluation leakage flag is set")
        result[:, expert_id] = pred[:, 1]
    if not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("invalid full-fit expert output")
    return result


def assemble_tokens(time_values: np.ndarray, iron_parent: np.ndarray) -> np.ndarray:
    """Return iron + 13 time experts + aggregate in log coordinates."""
    t = np.asarray(time_values, dtype=np.float64)
    iron = np.asarray(iron_parent, dtype=np.float64).reshape(-1)
    if t.ndim != 2 or t.shape[0] != len(iron) or t.shape[1] != 13:
        raise ValueError("expected [rows,13] time experts and matching iron parent")
    if not np.isfinite(t).all() or not np.isfinite(iron).all() or (t <= 0).any() or (iron <= 0).any():
        raise ValueError("token values must be positive finite")
    aggregate = np.median(t, axis=1)
    return np.log(np.c_[iron, t, aggregate]).astype(np.float32)


def make_cross_attention_model(token_types: int = 15, d_model: int = 32,
                               correction_bound: float = 0.03):
    """Build the identity-initialized anchored dual cross-attention head.

    Importing torch is delayed so provenance checks remain cheap.  The caller
    must freeze this model's dimensions and correction bound in its run record.
    ``forward`` consumes log token values [batch,15] and returns positive
    physical predictions plus the bounded log correction.
    """
    import torch
    from torch import nn

    class ExpertTokenCrossAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.bound = float(correction_bound)
            self.value = nn.Linear(1, d_model)
            self.types = nn.Embedding(token_types, d_model)
            self.norm = nn.LayerNorm(d_model)
            self.query = nn.Parameter(torch.zeros(2, d_model))
            self.cross = nn.MultiheadAttention(d_model, 4, batch_first=True)
            self.head = nn.ModuleList([nn.Linear(d_model, 1), nn.Linear(d_model, 1)])
            self.conf = nn.ModuleList([nn.Linear(d_model, 1), nn.Linear(d_model, 1)])
            for layer in self.head:
                nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
            for layer in self.conf:
                nn.init.zeros_(layer.weight); nn.init.constant_(layer.bias, -2.0)

        def forward(self, token_log):
            if token_log.ndim != 2 or token_log.shape[1] != token_types:
                raise ValueError("expected [batch,15] log tokens")
            ids = torch.arange(token_types, device=token_log.device)
            h = self.norm(self.value(token_log[..., None]) + self.types(ids)[None])
            q = self.query[None].expand(token_log.shape[0], -1, -1)
            pooled, _ = self.cross(q, h, h, need_weights=False)
            raw = torch.cat([head(pooled[:, i]) for i, head in enumerate(self.head)], dim=1)
            conf = torch.cat([head(pooled[:, i]) for i, head in enumerate(self.conf)], dim=1)
            correction = self.bound * torch.tanh(raw) * torch.sigmoid(conf)
            center = torch.stack([token_log[:, 0], token_log[:, -1]], dim=1)
            return torch.exp(torch.clamp(center + correction, -25.0, 25.0)), correction

    return ExpertTokenCrossAttention()


def fit_cross_attention_head(token_log: np.ndarray, y: np.ndarray, *, seed: int,
                             epochs: int = 160, correction_bound: float = 0.03):
    """Fit the head on nested-OOF rows only; outer-valid labels are never accepted."""
    import torch
    torch.set_num_threads(THREADS_PER_WORKER)
    if token_log.ndim != 2 or token_log.shape[1] != 15 or y.shape != (len(token_log), 2):
        raise ValueError("head input shape mismatch")
    if not np.isfinite(token_log).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("nonfinite head input")
    torch.manual_seed(int(seed)); np.random.seed(int(seed)); random.seed(int(seed))
    model = make_cross_attention_model(15, 32, correction_bound)
    tx = torch.as_tensor(token_log, dtype=torch.float32)
    target = torch.as_tensor(np.log(y), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    curve = []
    for epoch in range(int(epochs)):
        pred, correction = model(tx)
        center = torch.stack([tx[:, 0], tx[:, -1]], dim=1)
        loss = torch.nn.functional.smooth_l1_loss(torch.log(pred), target)
        loss = loss + 0.02 * correction.square().mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0); opt.step()
        if epoch in (0, int(epochs) // 2, int(epochs) - 1):
            curve.append({"epoch": epoch, "loss": float(loss.detach())})
    return model, {"epochs": int(epochs), "curve": curve, "seed": int(seed),
                   "correction_bound": float(correction_bound), "trained_rows": len(token_log)}


def static_check(caps_dir: Path | None = None) -> dict:
    X, y, names = load_dataset()
    entries = load_expert_entries()
    checked = {"dataset_rows": len(X), "feature_count": X.shape[1], "experts": len(entries),
               "dataset_sha256": sha256(DATA), "time_source_sha256": sha256(DIST),
               "manifest_sha256": sha256(MANIFEST), "nested_parts": {}}
    if caps_dir is not None:
        for dev in range(3):
            p = Path(caps_dir) / f"dev{dev}.npz"
            q = np.load(p, allow_pickle=False)
            required = {"ti", "vi", "pt", "pv", "maxdiff", "retrain_maxdiff"}
            if required - set(q.files):
                raise ValueError(f"capsule dev{dev} missing {sorted(required - set(q.files))}")
            validate_outer_masks(q["ti"], q["vi"], len(X))
            parts = nested_parts(q["ti"], SEED + dev)
            checked["nested_parts"][f"dev{dev}"] = [len(p) for p in parts]
            if len(q["pt"]) != len(q["ti"]) or len(q["pv"]) != len(q["vi"]):
                raise ValueError(f"capsule dev{dev} parent/token length mismatch")
            if float(np.max(q["maxdiff"])) > 1e-8 or float(np.max(q["retrain_maxdiff"])) > 1e-8:
                raise ValueError(f"capsule dev{dev} parent reproduction gate failed")
    return checked


def main() -> None:
    global DATA, WARM, MANIFEST, DIST, CAPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run provenance and mask checks only")
    ap.add_argument("--data", type=Path, default=None,
                    help="dataset.npz path (useful on the verified remote host)")
    ap.add_argument("--warm-root", type=Path, default=None,
                    help="warm_experts root containing dev0/manifest.json and source/distribution.py")
    ap.add_argument("--caps", type=Path, default=None)
    ap.add_argument("--build-oof", type=int, choices=[0, 1, 2], default=None,
                    help="build nested time tokens for one outer fold")
    ap.add_argument("--out", type=Path, default=ROOT / "oof_tokens")
    args = ap.parse_args()
    if args.data is not None:
        DATA = args.data
    if args.warm_root is not None:
        WARM = args.warm_root
        MANIFEST = WARM / "dev0" / "manifest.json"
        DIST = WARM / "source" / "distribution.py"
    if args.caps is not None:
        CAPS = args.caps
    report = static_check(args.caps)
    if args.build_oof is None:
        report["status"] = "SOURCE_ONLY_STATIC_PASS"
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    X, y, names = load_dataset()
    entries = load_expert_entries()
    cap = np.load((args.caps or CAPS) / f"dev{args.build_oof}.npz", allow_pickle=False)
    validate_outer_masks(cap["ti"], cap["vi"], len(X))
    tokens, parts = build_time_oof_tokens(X, y, cap["ti"], entries, names, SEED + args.build_oof)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"dev{args.build_oof}_time_oof.npz"
    np.savez_compressed(out, rows=cap["ti"], tokens_log=tokens,
                        part0=parts[0], part1=parts[1], part2=parts[2])
    report.update(status="NESTED_OOF_TIME_TOKENS_COMPLETED", dev=args.build_oof,
                  output=str(out), output_sha256=sha256(out), token_hash=hash_arrays(tokens),
                  source_hashes=[e["source_sha256"] for e in entries])
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
