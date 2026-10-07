from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression


ROOT = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\isotonic_log_v1")
DATA = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz")
PARENT = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07")
ROOT.mkdir(parents=True, exist_ok=True)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric(y: np.ndarray, pred: np.ndarray) -> dict:
    err = np.abs(pred.astype(float) - y.astype(float))
    wmape = err.sum(0) / np.abs(y.astype(float)).sum(0)
    return {
        "wmape_iron": float(wmape[0]),
        "wmape_time": float(wmape[1]),
        "mae_iron": float(err[:, 0].mean()),
        "mae_time": float(err[:, 1].mean()),
    }


ds = np.load(DATA, allow_pickle=True)
y = np.asarray(ds["y"], dtype=float)
report = {
    "schema": "log_isotonic_parent_calibration_v1",
    "status": "COMPLETED",
    "source": {
        "dataset_sha256": sha(DATA),
        "method": "training-fold W07 OOF log isotonic calibration; provided inner selection gate; no official feedback",
    },
    "folds": {},
}

for fold in ("dev0", "dev1", "dev2"):
    z = np.load(PARENT / fold / "predictions.npz", allow_pickle=True)
    train_idx = z["train_idx"].astype(int)
    valid_idx = z["valid_idx"].astype(int)
    sel_train_idx = z["selection_train_idx"].astype(int)
    sel_valid_idx = z["selection_valid_idx"].astype(int)
    train_oof = z["train_oof"].astype(float)
    valid_pred = z["valid_pred"].astype(float)

    # The parent capsule supplies a disjoint inner split.  Fit calibration on
    # selection-train OOF predictions only, then gate against selection-valid.
    inner_pred = np.zeros((len(sel_valid_idx), 2), dtype=float)
    for j in range(2):
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
        iso.fit(
            np.log(np.maximum(z["selection_train_oof"][:, j], 1e-6)),
            np.log(np.maximum(y[sel_train_idx, j], 1e-6)),
        )
        inner_pred[:, j] = np.exp(
            iso.predict(np.log(np.maximum(z["selection_valid_pred"][:, j], 1e-6)))
        )

    inner_base = metric(y[sel_valid_idx], z["selection_valid_pred"])
    inner_candidate = metric(y[sel_valid_idx], inner_pred)
    inner_gain = [
        inner_base["wmape_iron"] - inner_candidate["wmape_iron"],
        inner_base["wmape_time"] - inner_candidate["wmape_time"],
    ]
    use_calibration = bool(inner_gain[0] > 0 and inner_gain[1] > 0)

    if use_calibration:
        pred = np.zeros((len(valid_idx), 2), dtype=float)
        for j in range(2):
            iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
            iso.fit(
                np.log(np.maximum(train_oof[:, j], 1e-6)),
                np.log(np.maximum(y[train_idx, j], 1e-6)),
            )
            pred[:, j] = np.exp(
                iso.predict(np.log(np.maximum(valid_pred[:, j], 1e-6)))
            )
    else:
        pred = valid_pred.copy()

    outer_base = metric(y[valid_idx], valid_pred)
    outer_candidate = metric(y[valid_idx], pred)
    gain = [
        outer_base["wmape_iron"] - outer_candidate["wmape_iron"],
        outer_base["wmape_time"] - outer_candidate["wmape_time"],
    ]
    out = ROOT / fold
    out.mkdir(exist_ok=True)
    pred_path = out / "prediction.npz"
    np.savez_compressed(pred_path, valid_idx=valid_idx, pred=pred)
    fold_report = {
        "train_rows": int(len(train_idx)),
        "valid_rows": int(len(valid_idx)),
        "inner_rows": int(len(sel_valid_idx)),
        "inner_base": inner_base,
        "inner_candidate": inner_candidate,
        "inner_gain": [float(v) for v in inner_gain],
        "inner_gate": use_calibration,
        "outer_base": outer_base,
        "outer_candidate": outer_candidate,
        "gain_vs_parent": [float(v) for v in gain],
        "prediction_sha256": sha(pred_path),
    }
    (out / "RESULT.json").write_text(
        json.dumps(fold_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report["folds"][fold] = fold_report

report["all_folds_both_positive"] = all(
    r["gain_vs_parent"][0] > 0 and r["gain_vs_parent"][1] > 0
    for r in report["folds"].values()
)
report["mean_gain"] = [
    float(np.mean([r["gain_vs_parent"][j] for r in report["folds"].values()]))
    for j in range(2)
]
(ROOT / "RESULT.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(
    json.dumps(
        {
            "all_folds_both_positive": report["all_folds_both_positive"],
            "mean_gain": report["mean_gain"],
            "folds": {
                k: (v["inner_gate"], v["gain_vs_parent"])
                for k, v in report["folds"].items()
            },
        },
        ensure_ascii=False,
        indent=2,
    )
)
