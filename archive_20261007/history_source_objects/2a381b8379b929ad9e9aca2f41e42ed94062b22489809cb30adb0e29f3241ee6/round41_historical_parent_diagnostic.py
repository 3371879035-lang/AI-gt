"""Round41 diagnostic against the preserved historical MDV2 teacher.

This is deliberately separate from the T2 deployment experiment.  The frozen
T2 test vector has no outer-train parent predictions, so the strict T2 runner
must remain blocked.  The archived v6 teacher packs do contain honest
outer-train OOF predictions for dev0/dev1; this script uses those packs only
to answer whether the new two-level predictive-coding correction has a signal
at all.  It never reads test labels and cannot create a submission ZIP.
"""
from __future__ import annotations
import hashlib, importlib.util, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
REPO = Path(r"D:\AI+钢铁\repro_repo")
ROUND41 = ROOT / "round41_predictive_coding.py"
OUT = ROOT / "round41_historical_parent_diagnostic.json"
FOLDS = {
    "dev0": REPO / "work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json",
    "dev1": REPO / "work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json",
}

def ahash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def wmape(y, p):
    return float(np.abs(np.asarray(y) - np.asarray(p)).sum() / np.abs(np.asarray(y)).sum())

def main():
    pc = load_module("round41_pc_diag", ROUND41)
    core = load_module("round41_core_diag", REPO / "work/v20y_final_20260926/core.py")
    data = core.read_train(REPO / "work/v20y_final_20260926/data")
    names = list(core.ALL_FEATURES)
    x = data[names].to_numpy(float)
    y = data[["tap_iron", "tap_time_len"]].to_numpy(float)
    pc.CURRENT_NAMES = names
    rows = []
    for fold, protocol in FOLDS.items():
        d = json.loads(protocol.read_text(encoding="utf-8"))
        tr = np.asarray(d["fold"]["train"], dtype=int)
        va = np.asarray(d["fold"]["valid"], dtype=int)
        pack = REPO / "work/agent_dream_20260927_v6/teachers/packs" / f"{fold}_260927.npz"
        with np.load(pack, allow_pickle=False) as z:
            parent_train = np.asarray(z["full_oof"], float)
            pack_rows = np.asarray(z["outer_rows"], int)
        if not np.array_equal(pack_rows, tr) or parent_train.shape != (len(tr),):
            raise ValueError(f"{fold}: teacher pack row identity/shape mismatch")
        valid_md, _, reason = pc.strict_mdv2_outer(fold, va)
        if valid_md is None:
            raise ValueError(f"{fold}: missing valid historical MDV2: {reason}")
        parent_valid = np.asarray(valid_md, float)[:, 1] if valid_md.ndim == 2 else np.asarray(valid_md, float)
        model = pc.PredictiveCoding().fit(x[tr])
        f0, e0 = model.features(x[tr], 0)
        f5, e5 = model.features(x[tr], pc.K_STEPS)
        fv0, ev0 = model.features(x[va], 0)
        fv5, ev5 = model.features(x[va], pc.K_STEPS)
        # Fixed predeclared ridge; no validation-label tuning or blend search.
        r0 = Ridge(alpha=10.0).fit(StandardScaler().fit_transform(f0), y[tr, 1] - parent_train)
        s0 = StandardScaler().fit(f0)
        r0 = Ridge(alpha=10.0).fit(s0.transform(f0), y[tr, 1] - parent_train)
        s5 = StandardScaler().fit(f5)
        r5 = Ridge(alpha=10.0).fit(s5.transform(f5), y[tr, 1] - parent_train)
        pred0 = parent_valid + r0.predict(s0.transform(fv0))
        pred5 = parent_valid + r5.predict(s5.transform(fv5))
        truth = y[va, 1]
        rows.append({
            "fold": fold, "train_rows": int(len(tr)), "valid_rows": int(len(va)),
            "parent_train_oof_sha256": ahash(parent_train),
            "parent_valid_source": "historical_valid_mdv2_reconstruction",
            "parent_wmape_time": wmape(truth, parent_valid),
            "zero_step_wmape_time": wmape(truth, pred0),
            "five_step_wmape_time": wmape(truth, pred5),
            "zero_step_delta_vs_parent": wmape(truth, parent_valid) - wmape(truth, pred0),
            "five_step_delta_vs_parent": wmape(truth, parent_valid) - wmape(truth, pred5),
            "energy_before_mean_train": float(np.mean(e0[:, 0])),
            "energy_after_mean_train": float(np.mean(e5[:, -1])),
            "energy_before_mean_valid": float(np.mean(ev5[:, 0])),
            "energy_after_mean_valid": float(np.mean(ev5[:, -1])),
        })
    result = {
        "round": 41, "status": "historical_parent_diagnostic_only",
        "protocol_valid_for_current_t2": False,
        "current_t2_gate": "blocked_missing_exact_fold_local_outer_train_mdv2",
        "mechanism": "two_level_latent_predictive_coding_fixed_energy_inference",
        "steps": [0, pc.K_STEPS], "ridge_alpha": 10.0,
        "folds": rows,
        "mean_parent_wmape_time": float(np.mean([r["parent_wmape_time"] for r in rows])),
        "mean_zero_step_wmape_time": float(np.mean([r["zero_step_wmape_time"] for r in rows])),
        "mean_five_step_wmape_time": float(np.mean([r["five_step_wmape_time"] for r in rows])),
        "mean_zero_step_delta_vs_parent": float(np.mean([r["zero_step_delta_vs_parent"] for r in rows])),
        "mean_five_step_delta_vs_parent": float(np.mean([r["five_step_delta_vs_parent"] for r in rows])),
        "no_test_labels_for_fitting": True, "no_rl": True, "no_zip": True,
        "note": "Historical diagnostic is not a T2 candidate and cannot justify deployment or official-score claims.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

if __name__ == "__main__":
    main()
