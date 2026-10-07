from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATASET = Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\dataset.npz")
PROTOCOL = Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\protocol.json")
PARENT_ROOT = Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\parents_w07")


PAIRS = ((19, 17), (5, 17), (10, 20), (9, 20))
RIDGE_LAMBDA = 10.0


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def metric(y, p):
    e = np.abs(p.astype(np.float64) - y.astype(np.float64))
    w = e.sum(0) / np.abs(y.astype(np.float64)).sum(0)
    return {"wmape_iron": float(w[0]), "wmape_time": float(w[1]),
            "mae_iron": float(e[:, 0].mean()), "mae_time": float(e[:, 1].mean()),
            "local_score": float(100.0 - 50.0 * w.sum())}


def design(raw, mean, scale):
    z = (raw[:, :21].astype(np.float64) - mean) / scale
    cols = [z[:, i] * z[:, j] for i, j in PAIRS]
    return np.column_stack([np.ones(len(z)), *cols])


def ridge_fit(phi, residual_scaled):
    a = phi.T @ phi + RIDGE_LAMBDA * np.eye(phi.shape[1])
    return np.linalg.solve(a, phi.T @ residual_scaled)


def apply(phi, coef, units):
    return phi @ coef * units


def main():
    ds = np.load(DATASET, allow_pickle=True)
    X = np.asarray(ds["X"], dtype=np.float32)
    y = np.asarray(ds["y"], dtype=np.float64)
    X[:, -1] -= 1.0
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    report = {
        "schema": "anchored_pair_ridge_nested_outer_v1",
        "status": "COMPLETED_LOCAL_CV",
        "source": {"dataset_sha256": sha(DATASET), "protocol_sha256": sha(PROTOCOL),
                   "recipe": "four P/C products + intercept, two normalized outputs, fixed ridge lambda=10, deterministic inner 80/20 dual gate"},
        "folds": {}, "official_candidate": False,
    }
    for fold in ("dev0", "dev1", "dev2"):
        train_idx = np.asarray(protocol["splits"][fold]["train"], dtype=np.int64)
        valid_idx = np.asarray(protocol["splits"][fold]["valid"], dtype=np.int64)
        parent = np.load(PARENT_ROOT / fold / "predictions.npz", allow_pickle=True)
        assert np.array_equal(train_idx, parent["train_idx"]) and np.array_equal(valid_idx, parent["valid_idx"])
        base_train = parent["train_oof"].astype(np.float64)
        base_valid = parent["valid_pred"].astype(np.float64)
        perm = np.random.default_rng(742 + int(fold[-1])).permutation(len(train_idx))
        cut = int(round(0.8 * len(train_idx)))
        fit_pos, inner_pos = perm[:cut], perm[cut:]
        fit_rows, inner_rows = train_idx[fit_pos], train_idx[inner_pos]
        mean = X[fit_rows, :21].mean(0).astype(np.float64)
        scale = X[fit_rows, :21].std(0, ddof=0).astype(np.float64)
        scale[scale < 1e-8] = 1.0
        units = np.abs(y[fit_rows]).mean(0)
        phi_fit = design(X[fit_rows], mean, scale)
        phi_inner = design(X[inner_rows], mean, scale)
        phi_valid = design(X[valid_idx], mean, scale)
        # First fit only on inner-fit rows. The outer valid labels are untouched until predictions are sealed.
        coef_inner = ridge_fit(phi_fit, (y[fit_rows] - base_train[fit_pos]) / units)
        p_inner = base_train[inner_pos] + apply(phi_inner, coef_inner, units)
        base_inner_metric = metric(y[inner_rows], base_train[inner_pos])
        cand_inner_metric = metric(y[inner_rows], p_inner)
        gi_inner = base_inner_metric["wmape_iron"] - cand_inner_metric["wmape_iron"]
        gt_inner = base_inner_metric["wmape_time"] - cand_inner_metric["wmape_time"]
        use = bool(gi_inner > 0 and gt_inner > 0)
        if use:
            coef = ridge_fit(design(X[train_idx], mean, scale), (y[train_idx] - base_train) / units)
            chosen = "ridge"
        else:
            coef = np.zeros((phi_valid.shape[1], 2), dtype=np.float64)
            chosen = "parent"
        # Candidate valid predictions are formed before reading/evaluating outer labels.
        pred_valid = base_valid + apply(phi_valid, coef, units)
        pred_train = base_train + apply(design(X[train_idx], mean, scale), coef, units)
        out = ROOT / "anchored_pair_ridge_nested" / fold
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "prediction.npz", pred=pred_valid.astype(np.float32), coef=coef.astype(np.float64))
        base_m = metric(y[valid_idx], base_valid)
        cand_m = metric(y[valid_idx], pred_valid)
        report["folds"][fold] = {
            "train_rows": len(train_idx), "inner_rows": len(inner_rows), "valid_rows": len(valid_idx),
            "base": base_m, "candidate": cand_m,
            "gain_iron": base_m["wmape_iron"] - cand_m["wmape_iron"],
            "gain_time": base_m["wmape_time"] - cand_m["wmape_time"],
            "inner_base": base_inner_metric, "inner_candidate": cand_inner_metric,
            "inner_gain_iron": float(gi_inner), "inner_gain_time": float(gt_inner),
            "decision": chosen, "coefficient_norm": float(np.linalg.norm(coef)),
            "prediction_sha256": sha(out / "prediction.npz"), "outer_labels_used_after_prediction_seal": True,
            "train_fit_metric": metric(y[train_idx], pred_train),
        }
    rows = [report["folds"][f] for f in ("dev0", "dev1", "dev2")]
    report["all_folds_both_positive"] = all(r["gain_iron"] > 0 and r["gain_time"] > 0 for r in rows)
    report["mean_gain_iron"] = float(np.mean([r["gain_iron"] for r in rows]))
    report["mean_gain_time"] = float(np.mean([r["gain_time"] for r in rows]))
    report["warning"] = "Local row-excluded nested inner-gated test against W07 parent OOF predictions; not E235/T2 deployment and not an official candidate."
    write(ROOT / "ANCHORED_PAIR_RIDGE_NESTED_RESULTS.json", report)
    print(json.dumps({k: report[k] for k in ("all_folds_both_positive", "mean_gain_iron", "mean_gain_time", "warning")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
