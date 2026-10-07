"""Build a legal nested parent OOF packet from the canonical raw22 package.

For each outer development split, the outer-valid labels never enter any fit.
The parent prediction on outer-train rows is itself produced by three inner
fits, each trained only on its inner-train rows.  The outer parent is then
refit on all outer-train rows and predicts outer-valid rows.  This is a
replacement for the old in-sample ``parent_fit_oof`` field used by v23/v24.

This script intentionally writes no candidate ZIP and is a research packet
only.  It fails closed on split overlap, prediction coverage, nonpositive or
nonfinite values, and missing source hashes.
"""
from __future__ import annotations
import argparse, hashlib, importlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PKG = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package")
SRC = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\v20y_source")
DATA = PKG / "dataset.npz"
PROTOCOL = PKG / "protocol.json"

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def load_parent():
    sys.path.insert(0, str(SRC))
    # The frozen module is legal only as a fold-local cold fit; no old model
    # object or reference prediction is loaded here.
    return importlib.import_module("v20y_model").V20Y

def frame(X, y, ids, feature_names, include_y=True):
    cols = list(feature_names)
    d = pd.DataFrame(np.asarray(X, dtype=float), columns=cols)
    d.insert(0, "sample_id", np.asarray(ids).astype(str))
    if include_y:
        yy = np.asarray(y, dtype=float)
        d["tap_iron"], d["tap_time_len"] = yy[:, 0], yy[:, 1]
    return d

def split3(idx: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    p = rng.permutation(np.asarray(idx, dtype=np.int64))
    return [x for x in np.array_split(p, 3)]

def check_partition(parts, universe, name):
    u = np.concatenate(parts) if parts else np.array([], dtype=np.int64)
    if len(u) != len(np.unique(u)) or set(u.tolist()) != set(np.asarray(universe).tolist()):
        raise RuntimeError(f"{name}_not_exact_partition")

def build_outer(dev: int, X, y, ids, names, split, out: Path, seed: int):
    Parent = load_parent()
    tr = np.asarray(split["train"], dtype=np.int64)
    va = np.asarray(split["valid"], dtype=np.int64)
    if np.intersect1d(tr, va).size or len(np.unique(np.r_[tr, va])) != len(tr) + len(va):
        raise RuntimeError("outer_overlap")
    # Inner OOF parent prediction for every outer-train row.
    inner_parts = split3(tr, seed + dev)
    check_partition(inner_parts, tr, "inner")
    parent_train_oof = np.full((len(X), 2), np.nan, dtype=np.float64)
    fit_records = []
    t0 = time.time()
    for j, inner_va in enumerate(inner_parts):
        inner_tr = np.setdiff1d(tr, inner_va, assume_unique=False)
        if np.intersect1d(inner_tr, inner_va).size:
            raise RuntimeError("inner_overlap")
        dtr = frame(X[inner_tr], y[inner_tr], ids[inner_tr], names, True)
        # Construct validation features without materialising validation
        # targets.  The target array is retained only for the fit partition.
        xva = frame(X[inner_va], None, ids[inner_va], names, False)
        m = Parent().fit(dtr)
        pv = np.asarray(m.predict(xva), dtype=float)
        if pv.shape != (len(inner_va), 2) or not np.isfinite(pv).all() or (pv <= 0).any():
            raise RuntimeError("invalid_inner_prediction")
        parent_train_oof[inner_va] = pv
        fit_records.append({
            "inner_fold": j, "fit_idx_sha256": hashlib.sha256(inner_tr.tobytes()).hexdigest(),
            "valid_idx_sha256": hashlib.sha256(inner_va.tobytes()).hexdigest(),
            "fit_rows": int(len(inner_tr)), "valid_rows": int(len(inner_va)),
            "validation_labels_passed_to_fit": False,
            "prediction_sha256": hashlib.sha256(pv.tobytes()).hexdigest(),
        })
    if not np.isfinite(parent_train_oof[tr]).all(): raise RuntimeError("incomplete_inner_oof")
    # Cold outer fit receives only outer-train labels; outer-valid labels are
    # held back until the caller's scoring/audit phase.
    dtr = frame(X[tr], y[tr], ids[tr], names, True)
    # Outer holdout features are target-free.  Labels are intentionally not
    # materialised until a separate post-prediction scorer/auditor needs them.
    xva = frame(X[va], None, ids[va], names, False)
    m = Parent().fit(dtr)
    outer_pred = np.asarray(m.predict(xva), dtype=float)
    if outer_pred.shape != (len(va), 2) or not np.isfinite(outer_pred).all() or (outer_pred <= 0).any():
        raise RuntimeError("invalid_outer_prediction")
    # Save only X/y plus indices and nested predictions.  This is not a model
    # checkpoint; all provenance needed to reproduce the fits is recorded.
    out.mkdir(parents=True, exist_ok=True)
    packet = out / f"dev{dev}_nested_parent_oof.npz"
    np.savez_compressed(packet, X_fit=X[tr], y_fit=y[tr], ids_fit=ids[tr],
                        parent_fit_oof=parent_train_oof[tr],
                        X_query=X[va], ids_query=ids[va], parent_query=outer_pred,
                        fold_train_global=tr, fold_hold_global=va)
    meta = {
        "schema": "legal_nested_parent_oof_v25",
        "status": "COMPLETED",
        "dev": int(dev), "seed": int(seed + dev),
        "fit_rows": int(len(tr)), "hold_rows": int(len(va)),
        "outer_fit_labels_only": True,
        # The canonical NPZ is read by this packet-builder and contains y for
        # all official development rows.  The hold labels are never passed to
        # V20Y.fit or used by this builder's predictions; the downstream v25
        # worker consumes only this packet, whose X_query has no y field.
        "outer_hold_labels_loaded": True,
        "outer_hold_labels_passed_to_fit": False,
        "outer_hold_labels_used_for_selection": False,
        "inner_oof_exact_cover": True,
        "inner_fits": fit_records,
        "packet_sha256": sha(packet),
        "packet_keys": ["X_fit", "y_fit", "ids_fit", "parent_fit_oof", "X_query", "ids_query", "parent_query", "fold_train_global", "fold_hold_global"],
        "source_hashes": {str(p): sha(p) for p in sorted(SRC.glob("*.py"))},
        "builder_source_sha256": sha(Path(__file__)),
        "dataset_sha256": sha(DATA), "protocol_sha256": sha(PROTOCOL),
        "seconds": time.time() - t0,
    }
    (out / f"dev{dev}_STATUS.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, nargs="+", default=[0])
    ap.add_argument("--out", type=Path, default=HERE / "runs")
    ap.add_argument("--seed", type=int, default=20261005)
    a = ap.parse_args()
    z = np.load(DATA, allow_pickle=False); p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    X, y, ids, names = z["X"], z["y"], z["ids"], z["names"]
    if X.shape != (len(y), len(names)) or y.shape != (len(ids), 2): raise RuntimeError("dataset_shape")
    result = {str(d): build_outer(d, X, y, ids, names, p["splits"][f"dev{d}"], a.out, a.seed) for d in a.dev}
    report = {"schema": "legal_nested_parent_oof_v25_batch", "status": "COMPLETED", "devs": result,
              "query_labels_used": False, "official_or_test_labels_used": False,
              "dataset_sha256": sha(DATA), "protocol_sha256": sha(PROTOCOL)}
    (a.out / "BATCH_STATUS.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))

if __name__ == "__main__": main()
