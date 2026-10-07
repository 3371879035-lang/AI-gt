from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SOURCE = Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\gami_pair_v2\source")
DATASET = Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\dataset.npz")
PROTOCOL = Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\protocol.json")
sys.path.insert(0, str(SOURCE))
from engine import Engine  # noqa: E402
from state_tools import digest  # noqa: E402


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = np.abs(pred.astype(np.float64) - y.astype(np.float64))
    wmape = err.sum(axis=0) / np.abs(y.astype(np.float64)).sum(axis=0)
    return {
        "wmape_iron": float(wmape[0]),
        "wmape_time": float(wmape[1]),
        "mae_iron": float(err[:, 0].mean()),
        "mae_time": float(err[:, 1].mean()),
        "local_score": float(100.0 - 50.0 * wmape.sum()),
    }


def load_data():
    ds = np.load(DATASET, allow_pickle=True)
    X = np.asarray(ds["X"], dtype=np.float32)
    y = np.asarray(ds["y"], dtype=np.float32)
    ids = [str(x) for x in ds["ids"].tolist()]
    names = [str(x) for x in ds["names"].tolist()]
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert X.shape == (2754, 22) and y.shape == (2754, 2)
    # The canonical packet contract encodes spout_no as 0/1; the source
    # dataset stores the same two categories as 1/2.  Freeze this mapping
    # before any fold statistics are computed.
    assert set(np.unique(X[:, -1]).tolist()) == {1.0, 2.0}
    X[:, -1] = X[:, -1] - 1.0
    assert len(ids) == len(set(ids)) and len(names) == 22 and names[-1] == "spout_no"
    return X, y, ids, names, protocol


def make_fit(X, y, ids, names, train_ids):
    idx = np.asarray(train_ids, dtype=np.int64)
    raw = X[idx]
    target = y[idx]
    return {
        "raw22": torch.from_numpy(raw.copy()),
        "targets": torch.from_numpy(target.copy()),
        "ids": [ids[int(i)] for i in idx],
        "fit_units": torch.from_numpy(np.abs(target).mean(axis=0).astype(np.float32)),
        "feature_names": names,
    }


def run_phase(fold, arm, fit, X, ids, valid_ids, binding, source_snapshot):
    out = ROOT / "runs" / fold / arm
    out.mkdir(parents=True, exist_ok=True)
    if arm == "M":
        cfg = {"seed": 742, "phase": "main", "arm": "M", "lr": 0.001,
               "weight_decay": 0.0, "batch": 128, "clip": 5.0,
               "optimizer": "Adam", "clarity_lambda": 0.1}
        engine = Engine(fit, cfg, binding, device="cpu", max_updates=500)
        parent_snapshot = None
    else:
        cfg = {"seed": 742, "phase": "pair", "arm": arm, "lr": 0.001,
               "weight_decay": 0.0, "batch": 128, "clip": 5.0,
               "optimizer": "Adam", "clarity_lambda": 0.1}
        parent_path = ROOT / "runs" / fold / "M" / "step00500.pt"
        parent_snapshot = torch.load(parent_path, map_location="cpu", weights_only=False)
        engine = Engine(fit, cfg, binding, device="cpu", max_updates=500, parent=parent_snapshot)
    start = time.time()
    for _ in range(500):
        engine.update()
    state = engine.snapshot()
    ckpt = out / "step00500.pt"
    torch.save(state, ckpt)
    # Feature-only held prediction is sealed before held labels are read below.
    valid_raw = torch.from_numpy(X[np.asarray(valid_ids, dtype=np.int64)])
    before = digest(engine.computational_state())
    pred = engine.predict(valid_raw).numpy()
    assert digest(engine.computational_state()) == before
    pred_path = out / "valid_prediction.pt"
    torch.save({"ids": [ids[int(i)] for i in valid_ids], "pred": torch.from_numpy(pred)}, pred_path)
    write(out / "RUN.json", {
        "status": "COMPLETED_FEATURE_ONLY",
        "fold": fold,
        "arm": arm,
        "updates": 500,
        "fit_rows": len(fit["ids"]),
        "valid_rows": len(valid_ids),
        "checkpoint_sha256": sha(ckpt),
        "prediction_sha256": sha(pred_path),
        "source_snapshot": source_snapshot,
        "parent_checkpoint_sha256": sha(ROOT / "runs" / fold / "M" / "step00500.pt") if arm != "M" else None,
        "state_digest_before_decode": before,
        "elapsed_seconds": time.time() - start,
        "held_labels_read": False,
        "query_truth_present": False,
    })
    return pred_path


def main():
    torch.set_num_threads(int(os.environ.get("GAMI_THREADS", "4")))
    torch.use_deterministic_algorithms(True)
    X, y, ids, names, protocol = load_data()
    source_snapshot = {p.name: sha(p) for p in (SOURCE / "model.py", SOURCE / "engine.py", SOURCE / "state_tools.py")}
    source_snapshot.update({"dataset.npz": sha(DATASET), "protocol.json": sha(PROTOCOL)})
    binding_base = {"scope": "gami_pair_outer_v1", "source_snapshot": source_snapshot}
    folds = {}
    for fold in ("dev0", "dev1", "dev2"):
        train_ids = [int(v) for v in protocol["splits"][fold]["train"]]
        valid_ids = [int(v) for v in protocol["splits"][fold]["valid"]]
        assert set(train_ids).isdisjoint(valid_ids)
        fit = make_fit(X, y, ids, names, train_ids)
        fold_binding = dict(binding_base, fold=fold, train_ids_sha256=digest(train_ids), valid_ids_sha256=digest(valid_ids))
        paths = {}
        paths["M"] = run_phase(fold, "M", fit, X, ids, valid_ids, fold_binding, source_snapshot)
        paths["P"] = run_phase(fold, "P", fit, X, ids, valid_ids, fold_binding, source_snapshot)
        paths["C"] = run_phase(fold, "C", fit, X, ids, valid_ids, fold_binding, source_snapshot)
        # Only after all feature-only predictions are sealed are held labels read for metrics.
        y_valid = y[np.asarray(valid_ids, dtype=np.int64)]
        fold_rows = {}
        for arm, path in paths.items():
            pred = torch.load(path, map_location="cpu", weights_only=False)["pred"].numpy()
            fold_rows[arm] = metrics(y_valid, pred)
        folds[fold] = {"train_rows": len(train_ids), "valid_rows": len(valid_ids), "metrics": fold_rows,
                       "prediction_paths": {k: str(v) for k, v in paths.items()}, "held_labels_read": True}
        write(ROOT / "folds" / f"{fold}_METRICS.json", folds[fold])
    # Predeclared deployment gate: P and C must each improve both outputs against M on every fold.
    gate = {}
    for arm in ("P", "C"):
        deltas = []
        for fold in folds:
            base = folds[fold]["metrics"]["M"]
            cand = folds[fold]["metrics"][arm]
            deltas.append({"fold": fold, "gain_iron": base["wmape_iron"] - cand["wmape_iron"],
                           "gain_time": base["wmape_time"] - cand["wmape_time"]})
        gate[arm] = {"per_fold": deltas,
                     "all_folds_both_positive": all(x["gain_iron"] > 0 and x["gain_time"] > 0 for x in deltas),
                     "mean_gain_iron": float(np.mean([x["gain_iron"] for x in deltas])),
                     "mean_gain_time": float(np.mean([x["gain_time"] for x in deltas]))}
    report = {"schema": "gami_pair_outer_dual_target_v1", "status": "COMPLETED_LOCAL_CV",
              "folds": folds, "gate": gate, "official_candidate": False,
              "query_truth_present": False, "outer_labels_read_after_prediction_seal": True,
              "hard_gate": "every fold and arm must improve both iron and time; no ZIP from this local CV",
              "source_snapshot": source_snapshot}
    write(ROOT / "RESULTS.json", report)
    print(json.dumps({"status": report["status"], "gate": gate}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
