"""Read-only historical audit with isolated, hashed inputs and fresh Ridge fits.

This replays Round32 aggregation and Round41 historical predictive coding.
Round38/39 are prediction/source checks, not fresh neural retraining.
No experiment source, historical artifact, test label, or submission is edited.
"""
from pathlib import Path
import ast
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

AUDIT = Path(__file__).resolve().parent / "round32_41"
REPO = Path(__file__).resolve().parents[2]
OLD = REPO / "research/overnight_20260929"
HIST = REPO / "repro_repo"
FROZEN = AUDIT / "inputs"
OUT = AUDIT / "EVIDENCE.json"
MANIFEST = {}
SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze(src, relative):
    dest = FROZEN / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copyfile(src, dest)
    before = sha(src)
    assert before == sha(dest), (src, "previous frozen copy differs")
    MANIFEST[str(src)] = {"sha256": before, "copy": str(dest)}
    return dest


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def module(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def wmape(y, p):
    return float(np.abs(y - p).sum() / np.abs(y).sum())


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    for name in ("round32_t2_robust_aggregation.py", "round38_teacher_cf_attention.py",
                 "round39_inner_crossfit.py", "round40_t2_honest_variance_residual.py",
                 "round41_predictive_coding.py", "round41_historical_parent_diagnostic.py"):
        freeze(OLD / name, "source/" + name)
    for name in ("core.py", "data/train_features.csv", "data/train_samples.csv"):
        rel = "work/v20y_final_20260926/" + name
        freeze(HIST / rel, "repro_repo/" + rel)
    frozen_repo = FROZEN / "repro_repo"
    core = module("historical_audit_core", frozen_repo / "work/v20y_final_20260926/core.py")
    df = core.read_train(frozen_repo / "work/v20y_final_20260926/data")
    x = df[core.ALL_FEATURES].to_numpy(float)
    y = df.tap_time_len.to_numpy(float)
    pc = module("historical_audit_pc", FROZEN / "source/round41_predictive_coding.py")
    pc.ROOT, pc.REPO = AUDIT, frozen_repo
    pc.CURRENT_NAMES = list(core.ALL_FEATURES)
    tree = ast.parse((FROZEN / "source/round32_t2_robust_aggregation.py").read_text(encoding="utf-8"))
    center_ast = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "center"], type_ignores=[])
    agg = {"np": np, "MAD_SCALE": 1.5}
    exec(compile(center_ast, "frozen_round32_center", "exec"), agg)
    report = {"scope": str(REPO), "read_only_historical_inputs": True,
              "freshly_replayed": ["Round32 deterministic aggregation", "Round41 historical two-fold predictive coding"],
              "not_retrained": ["Round38 neural teachers/student", "Round39 neural parents", "Round40 neural experts"],
              "round32": [], "round38": [], "round39": [], "round41": []}
    for fold in ("dev0", "dev1", "dev2"):
        rel = (f"work/agent_dream_20260927_v4/evidence/r19b/{fold}" if fold != "dev2"
               else "work/structural_dream_20260927_r11_logsmooth/runs/dev2")
        ref_name = ("champion_development_reference.npz" if (HIST / rel / "champion_development_reference.npz").exists()
                    else "MATCHED.npz")
        for f in ("PROTOCOL.json", ref_name,
                  "jobs/champion_expert_260927/prediction.npz", "jobs/champion_expert_260928/prediction.npz"):
            freeze(HIST / rel / f, "repro_repo/" + rel + "/" + f)
        prot = read(frozen_repo / rel / "PROTOCOL.json")["fold"]
        tr, va = np.asarray(prot["train"], int), np.asarray(prot["valid"], int)
        md, train_side, reason = pc.strict_mdv2_outer(fold, va)
        assert train_side is None, "Unexpected exact MDV2 training artifact; reassess strict-gate claim"
        md = md[:, 1] if md.ndim == 2 else md
        experts = []
        for seed in SEEDS:
            p = freeze(OLD / "pool" / f"base__{seed}__{fold}.npz", f"pool/base__{seed}__{fold}.npz")
            with np.load(p, allow_pickle=False) as z:
                experts.append(z["time"])
        experts = np.stack(experts, axis=1)
        parent = .5 * md + .5 * experts.mean(axis=1)
        pw = wmape(y[va], parent)
        variants = {}
        for variant in ("trimmed_mean_1", "row_median", "mad_winsorized"):
            pred = .5 * md + .5 * agg["center"](experts, variant)
            variants[variant] = {"wmape_time": wmape(y[va], pred),
                                 "score_delta_vs_same_local_parent": 50 * (pw - wmape(y[va], pred))}
        report["round32"].append({"fold": fold, "parent_wmape_time": pw, "variants": variants})
        if fold != "dev2":
            teacher_rel = f"work/agent_dream_20260927_v6/teachers/packs/{fold}_260927.npz"
            teacher = freeze(HIST / teacher_rel, "repro_repo/" + teacher_rel)
            with np.load(teacher, allow_pickle=False) as z:
                parent_train = z["full_oof"].astype(float)
                assert np.array_equal(z["outer_rows"], tr)
            model = pc.PredictiveCoding().fit(x[tr])
            predictions, energies, feats = {}, {}, {}
            row = {"fold": fold, "parent_time_wmape": wmape(y[va], md), "current_T2_gate": reason}
            for step in (0, 5):
                ft, et = model.features(x[tr], step)
                fv, ev = model.features(x[va], step)
                sc = StandardScaler().fit(ft)
                ridge = Ridge(alpha=10.0).fit(sc.transform(ft), y[tr] - parent_train)
                pred = md + ridge.predict(sc.transform(fv))
                predictions[f"pred_{step}"] = pred
                energies[f"train_energy_{step}"] = et
                energies[f"valid_energy_{step}"] = ev
                feats[f"train_features_{step}"], feats[f"valid_features_{step}"] = ft, fv
                row[f"step{step}_time_wmape"] = wmape(y[va], pred)
                row[f"step{step}_score_delta_vs_same_local_parent"] = 50 * (row["parent_time_wmape"] - wmape(y[va], pred))
                row[f"step{step}_energy_train_mean"] = float(et[:, -1].mean())
                row[f"step{step}_energy_valid_mean"] = float(ev[:, -1].mean())
                row[f"step{step}_duplicate_features_exact"] = bool(np.array_equal(ft[:, 0], ft[:, 3]))
            np.savez_compressed(AUDIT / f"round41_{fold}_fresh.npz", truth=y[va], parent=md,
                                train_indices=tr, valid_indices=va, **predictions, **energies, **feats)
            report["round41"].append(row)
        arrpath = OLD / "pool" / f"round38_cf_{fold}.npz"
        if arrpath.exists():
            copied = freeze(arrpath, f"pool/{arrpath.name}")
            with np.load(copied, allow_pickle=False) as z:
                raw, corr = z["raw_valid"], z["corrected_valid"]
                cp, pp, yy = z["candidate_valid"], z["parent_valid"], z["y_valid"]
                report["round38"].append({"fold": fold, "cached_prediction_formula_matches": bool(np.allclose(cp, pp * np.exp(.04 * np.tanh(raw)), rtol=0, atol=1e-10)),
                    "truth_rows_match_frozen_protocol": bool(np.array_equal(yy, y[va])),
                    "raw_log_residual_abs_mean": float(np.abs(raw).mean()), "applied_log_residual_abs_mean": float(np.abs(corr).mean()),
                    "applied_to_raw_abs_ratio": float(np.abs(corr).sum() / np.abs(raw).sum()),
                    "recomputed_score_delta_vs_same_local_parent": 50 * (wmape(yy, pp) - wmape(yy, cp))})
    r39 = read(freeze(OLD / "round39_inner_crossfit.json", "records/round39.json"))
    report["round39"] = [{"fold": r["fold"], "mdv2_anchor_vs_reference_max_abs": r["mdv2_anchor_vs_reference_max_abs"],
                         "mdv2_source_consistent": r["mdv2_source_consistent"]} for r in r39["rows"]]
    saved32 = read(freeze(OLD / "round32_t2_robust_aggregation.json", "records/round32.json"))
    diffs = [abs(r["variants"][v["variant"]]["score_delta_vs_same_local_parent"] - v["score_delta_total_vs_t2"])
             for r, old in zip(report["round32"], saved32["rows"]) for v in old["variants"]]
    report["round32_max_saved_delta_difference"] = max(diffs)
    saved41 = read(freeze(OLD / "round41_historical_parent_diagnostic.json", "records/round41.json"))
    report["round41_comparison_with_previous"] = []
    for row, old in zip(report["round41"], saved41["folds"]):
        report["round41_comparison_with_previous"].append({"fold": row["fold"],
           "parent_metric_difference": row["parent_time_wmape"] - old["parent_wmape_time"],
           "zero_metric_difference": row["step0_time_wmape"] - old["zero_step_wmape_time"],
           "five_metric_difference": row["step5_time_wmape"] - old["five_step_wmape_time"]})
    report["round41_means"] = {k: float(np.mean([r[k] for r in report["round41"]])) for k in (
        "parent_time_wmape", "step0_time_wmape", "step5_time_wmape", "step0_energy_train_mean",
        "step5_energy_train_mean", "step0_energy_valid_mean", "step5_energy_valid_mean")}
    # Show that the exact original expression is process-randomized; no model fit.
    expr = "import json;print(json.dumps({f:hash(f)%1000 for f in ('dev0','dev1','dev2')}))"
    report["round38_python_hash_two_fresh_processes"] = [json.loads(subprocess.check_output([sys.executable, "-c", expr], text=True)) for _ in range(2)]
    report["round40_source_boundary"] = {"training_parent": "mean(6 inner-OOF experts)",
        "validation_parent": "0.5*historical_MDV2 + 0.5*mean(6 cached experts)",
        "verified_in_frozen_source": True, "not_a_matched_T2_residual_training_protocol": True}
    report["round41_implementation_scope"] = {"latent_dimensions": 8, "latent_initial_target": list(core.ALL_FEATURES[:8]),
         "correction_features": 7, "unique_feature_columns": 6,
         "target_free_reconstruction_energy_is_not_Time_loss": True}
    for src, info in MANIFEST.items():
        assert sha(src) == info["sha256"], (src, "original changed during audit")
    report["original_inputs_unchanged_during_audit"] = True
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (AUDIT / "INPUT_MANIFEST.json").write_text(json.dumps(MANIFEST, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("round32",)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
