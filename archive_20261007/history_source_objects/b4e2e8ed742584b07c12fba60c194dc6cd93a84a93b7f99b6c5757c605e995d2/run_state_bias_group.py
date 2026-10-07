from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\state_bias_group_v1")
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


def groups(x: np.ndarray, pressure_cut: float) -> np.ndarray:
    # Fixed state partition: spout category crossed with the learned training
    # median of total_press_diff.  No target or outer-valid information enters.
    spout = (x[:, -1] > 0.5).astype(int)
    pressure = (x[:, 0] >= pressure_cut).astype(int)
    return 2 * spout + pressure


ds = np.load(DATA, allow_pickle=True)
x = np.asarray(ds["X"], dtype=float)
y = np.asarray(ds["y"], dtype=float)
x[:, -1] -= 1.0
report = {
    "schema": "state_bias_group_v1",
    "status": "COMPLETED",
    "source": {
        "dataset_sha256": sha(DATA),
        "method": "four fixed spout x total_press_diff state groups; training-fold OOF log bias; inner dual gate; no official feedback",
    },
    "folds": {},
}

for fold in ("dev0", "dev1", "dev2"):
    z = np.load(PARENT / fold / "predictions.npz", allow_pickle=True)
    train_idx = z["train_idx"].astype(int)
    valid_idx = z["valid_idx"].astype(int)
    sel_train_idx = z["selection_train_idx"].astype(int)
    sel_valid_idx = z["selection_valid_idx"].astype(int)
    base_train = z["train_oof"].astype(float)
    base_valid = z["valid_pred"].astype(float)
    cut = float(np.median(x[sel_train_idx, 0]))

    def fit_offsets(fit_idx: np.ndarray, fit_pred: np.ndarray, apply_x: np.ndarray, apply_pred: np.ndarray):
        gg_fit = groups(x[fit_idx], cut)
        log_res = np.log(np.maximum(y[fit_idx], 1e-6)) - np.log(np.maximum(fit_pred, 1e-6))
        offsets = np.zeros((4, 2), dtype=float)
        counts = []
        for g in range(4):
            take = gg_fit == g
            counts.append(int(take.sum()))
            if take.any():
                offsets[g] = np.mean(log_res[take], axis=0)
        gg_apply = groups(apply_x, cut)
        pred = apply_pred * np.exp(offsets[gg_apply])
        return pred, offsets, counts

    inner_pred, inner_offsets, inner_counts = fit_offsets(
        sel_train_idx, z["selection_train_oof"].astype(float), x[sel_valid_idx], z["selection_valid_pred"].astype(float)
    )
    inner_base = metric(y[sel_valid_idx], z["selection_valid_pred"])
    inner_candidate = metric(y[sel_valid_idx], inner_pred)
    inner_gain = [
        inner_base["wmape_iron"] - inner_candidate["wmape_iron"],
        inner_base["wmape_time"] - inner_candidate["wmape_time"],
    ]
    use = bool(inner_gain[0] > 0 and inner_gain[1] > 0)
    if use:
        pred, offsets, counts = fit_offsets(train_idx, base_train, x[valid_idx], base_valid)
    else:
        pred, offsets, counts = base_valid.copy(), np.zeros((4, 2)), []
    outer_base = metric(y[valid_idx], base_valid)
    outer_candidate = metric(y[valid_idx], pred)
    gain = [
        outer_base["wmape_iron"] - outer_candidate["wmape_iron"],
        outer_base["wmape_time"] - outer_candidate["wmape_time"],
    ]
    out = ROOT / fold
    out.mkdir(exist_ok=True)
    pred_path = out / "prediction.npz"
    np.savez_compressed(pred_path, valid_idx=valid_idx, pred=pred)
    row = {
        "train_rows": int(len(train_idx)),
        "valid_rows": int(len(valid_idx)),
        "pressure_cut": cut,
        "inner_base": inner_base,
        "inner_candidate": inner_candidate,
        "inner_gain": [float(v) for v in inner_gain],
        "inner_gate": use,
        "inner_group_counts": inner_counts,
        "outer_base": outer_base,
        "outer_candidate": outer_candidate,
        "gain_vs_parent": [float(v) for v in gain],
        "outer_offsets": offsets.tolist(),
        "prediction_sha256": sha(pred_path),
    }
    (out / "RESULT.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    report["folds"][fold] = row

report["all_folds_both_positive"] = all(
    r["gain_vs_parent"][0] > 0 and r["gain_vs_parent"][1] > 0 for r in report["folds"].values()
)
report["mean_gain"] = [
    float(np.mean([r["gain_vs_parent"][j] for r in report["folds"].values()])) for j in range(2)
]
(ROOT / "RESULT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"all_folds_both_positive": report["all_folds_both_positive"], "mean_gain": report["mean_gain"], "folds": {k: (v["inner_gate"], v["gain_vs_parent"]) for k, v in report["folds"].items()}}, ensure_ascii=False, indent=2))
