"""Strict fold-local warm expert training (smoke-capable).

This runner is intentionally independent of ``parent_oof_rebuild_v1``.  It
trains one warm JointExperts model from the 733/734-row fold train set and
only supplies X/parent predictions for the hold rows.  Hold labels are loaded
by the external scorer, never by this training function.  Every run writes a
model, optimizer state, all RNG states, curves, and a manifest with hashes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np

# CPU-only and bounded threading.  The full schedule is 10 processes x 2
# threads.  A one-fold smoke run necessarily uses one process (2 threads) so
# it does not waste nine duplicate experiments.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

ROOT = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\parent_fold_warm_v1")
DATA_ROOT = Path(r"D:\AI+钢铁2\research\20261002_until22")
DATA = DATA_ROOT / "data" / "dataset.npz"
WARM_ROOT = DATA_ROOT / "data" / "warm_experts"
V18 = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_projection_v18\caps")
PARENT_CAP = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\pair_graph_20_causal_v1\run_20261005_030144\parent_capsules")
SNAP = DATA_ROOT / "snapshots" / "19c608ff0c59b37bfb9b"
WARM_SRC = SNAP / "warm_sharpness.py"
SHARP_SRC = SNAP / "sharpness.py"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_mod(path: Path, name: str):
    # warm_sharpness imports sharpness by module name; bind only our frozen
    # snapshot, never a working-directory module.
    if "sharpness" not in sys.modules:
        sm = importlib.util.spec_from_file_location("sharpness", SHARP_SRC)
        sx = importlib.util.module_from_spec(sm)
        sys.modules["sharpness"] = sx
        sm.loader.exec_module(sx)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_inputs(dev: int, fold: int):
    cap = np.load(V18 / f"dev{dev}.npz", allow_pickle=False)
    if fold not in (0, 1, 2):
        raise ValueError("fold must be 0, 1, or 2")
    tr = np.asarray(cap[f"fold_train_{fold}"], dtype=np.int64)
    ho = np.asarray(cap[f"fold_hold_{fold}"], dtype=np.int64)
    if len(tr) not in (733, 734) or len(ho) not in (366, 367):
        raise ValueError(f"unexpected fold sizes train={len(tr)} hold={len(ho)}")
    if len(set(tr.tolist()) & set(ho.tolist())) or len(set(tr.tolist())) != len(tr):
        raise ValueError("fold train/hold overlap or duplicate")
    x, y = cap["X_fit"].astype(np.float64), cap["y_fit"].astype(np.float64)
    po = cap["parent_fit_oof"].astype(np.float64)
    if not np.isfinite(x[tr]).all() or not np.isfinite(y[tr]).all() or not np.isfinite(po).all():
        raise ValueError("nonfinite fold data")
    # Use the parent prediction capsule only as an input.  It contains no
    # labels and is explicitly recorded as not-yet-nested parent OOF.
    return cap, tr, ho, x, y, po


def load_entries(dev: int):
    manifest_path = WARM_ROOT / f"dev{dev}" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["refit"]["entries"]
    if len(entries) < 7:
        raise ValueError("warm pool has fewer than seven experts")
    # Verify sealed pool source/recipe artifacts.  Their full-fit weights are
    # intentionally *not* loaded below: a strict fold run must initialize
    # fresh from the source recipe and fold-train labels only.
    for e in entries:
        for key in ("checkpoint_path", "metadata_path", "source_path"):
            p = Path(e[key])
            if not p.exists():
                raise FileNotFoundError(p)
        if sha(Path(e["checkpoint_path"])) != e["checkpoint_sha256"]:
            raise ValueError("checkpoint hash mismatch")
        if sha(Path(e["metadata_path"])) != e["metadata_sha256"]:
            raise ValueError("metadata hash mismatch")
        if sha(Path(e["source_path"])) != e["source_sha256"]:
            raise ValueError("source hash mismatch")
    return manifest_path, manifest, entries


def fresh_fold_checkpoints(entries, fit_x, fit_y, names):
    """Create fresh expert state from source recipe and fold rows only.

    The historical pool checkpoints are provenance references, not starting
    weights.  Loading them would import full-fit training (and preprocessing)
    into a held-out fold.  Each source's own `_model` constructor recomputes
    target log-centres from ``fit_y``; input means/scales are recomputed here
    from ``fit_x``.
    """
    checkpoints, sources = [], []
    import types
    for entry in entries:
        source_text = Path(entry["source_path"]).read_text(encoding="utf-8-sig")
        module = types.ModuleType("_fold_local_distribution")
        exec(compile(source_text, "<sealed_fold_distribution_source>", "exec"), module.__dict__)
        metadata = json.loads(Path(entry["metadata_path"]).read_text(encoding="utf-8"))
        recipe = module.validate_recipe(metadata["job"]["recipe"])
        feature_names = list(recipe["input_features"])
        cols = [names.index(n) for n in feature_names]
        center = np.asarray(fit_x[:, cols], dtype=np.float64).mean(0)
        scale = np.asarray(fit_x[:, cols], dtype=np.float64).std(0)
        scale = np.where(scale > 1e-8, scale, 1.)
        # _model creates an untrained, deterministic network and derives its
        # physical log-centre from y[:, target] supplied by this fold only.
        expert_seed = int(metadata["job"]["seed"])
        expert = module._model(len(cols), np.asarray(fit_y, dtype=np.float64), [1], recipe, expert_seed)
        checkpoints.append({
            "recipe": dict(recipe), "seed": expert_seed, "cols": [1],
            "center": center.tolist(), "scale": scale.tolist(),
            "state_dict": {k: v.detach().cpu().clone() for k, v in expert.state_dict().items()},
        })
        sources.append(source_text)
    return checkpoints, sources


def set_all_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_rng(path: Path, rng):
    import torch
    payload = {
        "python_random_state": random.getstate(),
        "numpy_legacy_state": np.random.get_state(),
        "numpy_generator_state": copy.deepcopy(rng.bit_generator.state),
        "torch_cpu_state": torch.get_rng_state().cpu().numpy().tolist(),
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        payload["torch_cuda_states"] = [x.cpu().numpy().tolist() for x in torch.cuda.get_rng_state_all()]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def train(dev: int, fold: int, out: Path, seed: int = 251005, smoke_epochs: int = 2):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    set_all_seed(seed)
    warm = load_mod(WARM_SRC, "warm_sharpness_fold_local")
    sharp = sys.modules["sharpness"]
    cap, tr, ho, x, y, parent = load_inputs(dev, fold)
    manifest_path, manifest, entries = load_entries(dev)
    names = np.load(DATA, allow_pickle=False)["names"].tolist()
    # Config is fixed by the selected E235 parent mechanism.  Smoke epochs
    # deliberately cap the first run; no full nine-fold schedule is launched.
    selected_capsule = json.loads((Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\pair_graph_20_causal_v1\run_20261005_030144\PARENT_CAPSULE.json")).read_text(encoding="utf-8"))
    selected = dict(selected_capsule[str(dev)]["selected"])
    planned_epochs = int(selected["epochs"])
    epochs = min(int(smoke_epochs), planned_epochs)
    config = {
        "objective": "pooled", "warm_entries": entries,
        "fit_idx": tr.tolist(), "query_idx": ho.tolist(),
        "batch_size": 128, "learning_rate": .0003, "weight_decay": 0.,
        "sharp_radius": .05, "freeze_bodies": bool(selected.get("freeze_bodies", False)),
        "coefficients": [float(e["coefficient"]) for e in entries],
        "experts": len(entries), "planned_epochs": planned_epochs,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "CONFIG.json").write_text(json.dumps({**config, "dev": dev, "fold": fold, "seed": seed,
        "actual_epochs": epochs, "smoke_only": True, "device": "cpu",
        "effective_threads": 2, "full_schedule_effective_threads": 20,
        "hold_labels_supplied_to_training": False, "query_target_fields": False},
        ensure_ascii=False, indent=2), encoding="utf-8")
    # Construct exactly as warm_sharpness.fit_predict, but retain optimizer/RNG.
    checkpoints, sources = fresh_fold_checkpoints(entries, x[tr], y[tr], names)
    run_cfg = dict(config)
    model = warm.JointExperts(run_cfg, names, seed, checkpoints, sources)
    # JointExperts.construct() pins torch to one thread for the historical
    # single-job adapter.  Restore this runner's declared two-thread budget
    # after construction (the full schedule uses ten isolated workers).
    torch.set_num_threads(2)
    model.loss_scale = float(y[tr, 1].mean())
    fit_x, fit_y, fit_parent = x[tr], y[tr], parent[tr]
    hold_x, hold_parent = x[ho], parent[ho]
    inputs = model.network.inputs(fit_x)
    with torch.no_grad():
        anchor = model.anchor_network.values(inputs)
    truth = torch.tensor(fit_y[:, 1], dtype=torch.float64)
    baseline = torch.tensor(fit_parent[:, 1], dtype=torch.float64)
    optimizer = torch.optim.AdamW([p for p in model.network.parameters() if p.requires_grad], lr=.0003, weight_decay=0.)
    rng = np.random.default_rng(seed)
    curves = [{"epoch": 0, "train_time_mae": float(np.abs(fit_parent[:,1]-fit_y[:,1]).mean()),
               "hold_time_mae": None, "hold_labels_used": False}]
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.network.train(); base_losses=[]; sharp_losses=[]
        order = rng.permutation(len(tr))
        for start in range(0, len(tr), 128):
            ids = order[start:start + 128]
            ids_t = torch.tensor(ids, dtype=torch.long)
            def closure():
                predicted = baseline[ids_t] + model.network.delta([a[ids_t] for a in inputs], anchor[ids_t], model.loss_scale)
                return abs(predicted - truth[ids_t]).mean() / model.loss_scale
            step = sharp.sharpness_step(model.network.parameters(), optimizer, closure, .05)
            base_losses.append(step["base_loss"]); sharp_losses.append(step["sharp_loss"])
        model.epochs = epoch
        pred_fit = model.predict(fit_x, fit_parent)
        curves.append({"epoch": epoch, "training_base_objective": float(np.mean(base_losses)),
            "training_perturbed_objective": float(np.mean(sharp_losses)),
            "train_time_mae": float(np.abs(pred_fit[:,1]-fit_y[:,1]).mean()),
            "hold_time_mae": None, "hold_labels_used": False})
        model.save(out / f"model_epoch{epoch:03d}.joblib")
        torch.save(optimizer.state_dict(), out / f"optimizer_epoch{epoch:03d}.pt")
        save_rng(out / f"rng_epoch{epoch:03d}.json", rng)
        (out / "CURVES.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")
    # Hold prediction is generated only after fitting.  No hold y enters this
    # function; scoring may compare it later outside the trainer.
    pred_hold = model.predict(hold_x, hold_parent)
    pred_fit = model.predict(fit_x, fit_parent)
    np.save(out / "fit_prediction.npy", pred_fit)
    np.save(out / "hold_prediction.npy", pred_hold)
    meta = {
        "schema": "parent_fold_warm_v1",
        "dev": dev, "fold": fold, "seed": seed,
        "fit_idx": tr.tolist(), "query_idx": ho.tolist(),
        "fit_count": len(tr), "hold_count": len(ho),
        "fit_labels_used": True, "hold_labels_supplied_to_training": False,
        "evaluation_labels_used": False, "query_target_fields": False,
        "parent_input_source": "strict_projection_v18.parent_fit_oof",
        "parent_input_nested": False,
        "parent_input_note": "This warm prerequisite uses recorded parent_fit_oof as input; strict nested parent rebuild remains a separate stage.",
        "warm_initialization_manifest": str(manifest_path),
        "warm_initialization_manifest_sha256": sha(manifest_path),
        "warm_initialization_mode": "fresh_fold_initialization_from_source_recipe",
        "full_fit_checkpoint_weights_loaded": False,
        "warm_source_sha256": sha(WARM_SRC), "sharpness_source_sha256": sha(SHARP_SRC),
        "dataset_sha256": sha(DATA), "source_sha256": sha(Path(__file__)),
        "planned_epochs": planned_epochs, "actual_epochs": epochs, "smoke_only": True,
        "duration_seconds": time.time()-started, "device": "cpu", "effective_threads": 2,
        "full_schedule_effective_threads": 20,
    }
    (out / "MANIFEST.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=251005)
    ap.add_argument("--smoke-epochs", type=int, default=2)
    args = ap.parse_args()
    print(json.dumps(train(args.dev, args.fold, args.out, args.seed, args.smoke_epochs), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
