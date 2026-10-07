"""Recompute metrics directly from the independently reproduced predictions."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
OLD = REPO / "research" / "overnight_20260929"
SNAP = ROOT / "parent_replay"
samples = pd.read_csv(SNAP / "data" / "train_samples.csv")
y = samples.tap_time_len.to_numpy(float)


def wmape(a, p):
    return float(np.abs(a - p).sum() / np.abs(a).sum())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def same_arrays(a, b):
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as z:
        return set(x.files) == set(z.files) and all(np.array_equal(x[k], z[k], equal_nan=True)
              if x[k].dtype.kind in "fc" else np.array_equal(x[k], z[k]) for k in x.files)


folds = []
parent_oof = np.empty(len(y))
for f in range(3):
    with np.load(SNAP / "nested" / f"fold{f}" / "data.npz", allow_pickle=False) as z:
        rows = z["outer_valid_idx"]
        parent_oof[rows] = z["parent_time_outer_valid"]
        folds.append(rows.copy())

checks = {"fresh_parent": read(ROOT / "PARENT_REPLAY_CHECK.json"),
          "frozen_T2_assembly": read(ROOT / "T2_OUTPUT_REPLAY.json"),
          "source_copies_unchanged": {k: sha(ROOT / "source" / k) == v["source_sha256"]
                         for k, v in read(ROOT / "SOURCE_MANIFEST.json")["source_files"].items()}}
table = [{"model": "reconstructed_parent", "mean_fold_time_wmape": float(np.mean([wmape(y[i], parent_oof[i]) for i in folds])),
          "pooled_time_wmape": wmape(y, parent_oof), "interpretation": "proxy only, not exact historical T2"}]
for line, old_line, key in [("deep_time_replay", "t2_deep_time_proxy/run2", "time"),
                           ("target_reparam_replay_sealed", "target_reparam_proxy_v2", "time_pred")]:
    paths = list((ROOT / line).glob("oof_*.npz" if key == "time" else "pred_*.npz"))
    values = {}
    equal = {}
    for p in sorted(paths):
        equal[p.name] = same_arrays(p, OLD / "pc_next" / old_line / p.name)
        with np.load(p, allow_pickle=False) as z:
            pred = z[key]
        mode = p.stem.rsplit("_", 1)[0].split("_", 1)[1]
        values.setdefault(mode, []).append(pred)
    checks[line] = {"arrays_equal_to_previous_by_file": equal, "all_equal": all(equal.values())}
    for mode, preds in values.items():
        w = [wmape(y[i], p[i]) for p in preds for i in folds]
        table.append({"model": mode, "line": line, "mean_fold_time_wmape": float(np.mean(w)),
                      "pooled_time_wmape_mean_across_seeds": float(np.mean([wmape(y, p) for p in preds])),
                      "fold_by_seed_time_wmape": [[wmape(y[i], p[i]) for i in folds] for p in preds]})

attention = read(ROOT / "attention_replay" / "report.json")
old_attention = read(OLD / "pc_next" / "attention_pc_proxy_v2" / "run" / "attention_pc_proxy_v2_summary_cold1.json")
captures = read(ROOT / "attention_replay" / "captured_predictions.json")
checks["attention_replay"] = {"summary_exact_equal": attention["variants"] == old_attention["variants"],
                             "per_primary_prediction_hash_equal": [], "recomputed_metric_max_abs_diff": 0.0}
metrics = {}
for call, rec in enumerate(captures):
    if call % 2:
        continue
    f = call // 16
    old_rec = next(q for q in old_attention["folds"][f]["variants"][rec["variant"]]["seeds"] if q["seed"] == rec["seed"])
    with np.load(ROOT / "attention_replay" / rec["prediction_file"], allow_pickle=False) as z:
        w = wmape(y[folds[f]], z["valid"])
    checks["attention_replay"]["per_primary_prediction_hash_equal"].append(rec["valid_hash"] == old_rec["prediction_sha256"])
    checks["attention_replay"]["recomputed_metric_max_abs_diff"] = max(checks["attention_replay"]["recomputed_metric_max_abs_diff"], abs(w - old_rec["outer_wmape"]))
    metrics.setdefault(rec["variant"], []).append(w)
for variant, values in metrics.items():
    table.append({"model": variant, "line": "attention_replay", "mean_fold_time_wmape": float(np.mean(values)),
                  "mean_metric_matches_runner": float(np.mean(values)) == attention["variants"][variant]["mean_outer_wmape"]})

# Inspect actual selection curves. No historical promotion decision is read.
target = read(ROOT / "target_reparam_replay_sealed" / "feedback.json")
checks["target_selection"] = {"selected_epochs": [r["selected_epochs"] for r in target["folds"]],
                              "one_epoch_cases": sum(r["selected_epochs"] == 1 for r in target["folds"]),
                              "total_seed_fold_variant_cases": len(target["folds"])}

# Recompute R25 from currently present cache arrays and the explicitly coded
# MDV2 recovery formula; these reused development subsets are NOT new holdouts.
repo = REPO / "repro_repo"
old_data = repo / "work" / "v20y_final_20260926" / "data"
cache = OLD / "pool"
r25_rows = []
inputs = {}
def arr(p, preferred):
    inputs[str(p)] = sha(p)
    with np.load(p, allow_pickle=False) as z:
        k = next(k for k in preferred if k in z.files)
        a = z[k].copy()
    return a

old_samples = pd.read_csv(old_data / "train_samples.csv")
assert samples.sample_id.tolist() == old_samples.sample_id.tolist()
assert np.array_equal(y, old_samples.tap_time_len.to_numpy(float))
for f in ("dev0", "dev1", "dev2"):
    branch = repo / "work" / "agent_dream_20260927_v4" / "evidence" / "r19b" / f
    alternate = repo / "work" / "structural_dream_20260927_r11_logsmooth" / "runs" / "dev2"
    protocol = branch / "PROTOCOL.json" if f != "dev2" else alternate / "PROTOCOL.json"
    ids = np.asarray(read(protocol)["fold"]["valid"], dtype=int)
    reference_path = branch / "champion_development_reference.npz"
    if f == "dev2" and not reference_path.exists():
        reference_path = alternate / "champion_development_reference.npz"
    reference = arr(reference_path, ("pred",))[:, 1] if reference_path.exists() else arr(branch / "MATCHED.npz", ("baseline",))[:, 1]
    old_experts = []
    for seed in (260927, 260928):
        p = branch / "jobs" / f"champion_expert_{seed}" / "prediction.npz"
        if f == "dev2" and not p.exists():
            p = alternate / "jobs" / f"champion_expert_{seed}" / "prediction.npz"
        old_experts.append(arr(p, ("raw", "pred"))[:, 1])
    mdv2 = 2 * reference - np.mean(old_experts, axis=0)
    base = [arr(cache / f"base__{s}__{f}.npz", ("time",)) for s in (260927, 260928, 260931, 260932, 260933, 260934)]
    extra = [arr(cache / f"round21_rg12__{s}__{f}.npz", ("time",)) for s in (260957, 260958)]
    p = cache / f"round25_ratio32__260960__{f}.npz"
    inputs[str(p)] = sha(p)
    with np.load(p, allow_pickle=False) as z:
        extra.append(z["ratio"] * z["anchor_valid"])
    parent = .5 * mdv2 + .5 * np.mean(base, axis=0)
    child = .5 * mdv2 + .5 * np.mean(base + extra, axis=0)
    r25_rows.append({"fold": f, "parent_time_wmape": wmape(y[ids], parent),
                     "r25_time_wmape": wmape(y[ids], child),
                     "score_delta_if_iron_inherited": 50 * (wmape(y[ids], parent) - wmape(y[ids], child)),
                     "rows": len(ids)})
checks["r25_current_cached_predictions"] = {"rows": r25_rows, "input_sha256": inputs,
       "limitation": "current cached predictions reevaluated only; not a new cold retraining or untouched holdout"}
saved_report = read(OLD / "round25_fresh_ratio32_portfolio.json")
for row, old_row in zip(r25_rows, saved_report["rows"]):
    row["saved_report_parent_time_wmape"] = old_row["parent_time_wmape"]
    row["saved_report_candidate_time_wmape"] = old_row["candidate_time_wmape"]
    row["saved_report_score_delta"] = old_row["score_delta_vs_base6"]
    row["parent_matches_saved_report"] = row["parent_time_wmape"] == old_row["parent_time_wmape"]
    row["candidate_matches_saved_report"] = row["r25_time_wmape"] == old_row["candidate_time_wmape"]
checks["r25_current_cached_predictions"]["saved_report_sha256"] = sha(OLD / "round25_fresh_ratio32_portfolio.json")
checks["r25_current_cached_predictions"]["interpretation"] = "Current cached parent metrics match exactly; current candidate metrics do not. The saved report alone cannot identify the changed component."
if (ROOT / "t2_expert_retraining" / "comparison.json").exists():
    checks["original_t2_expert_cold_retraining"] = read(ROOT / "t2_expert_retraining" / "comparison.json")

output = {"scope": str(REPO), "comparison_rule": "local matched parent only, no subtraction from official scores",
          "fresh_training": {"parent_expert_fits": 84, "deep_time_seed_fold_variant_evaluations": 18,
                              "target_seed_fold_variant_evaluations": 18,
                              "attention_seed_fold_variant_evaluations": 24,
                              "attention_same_process_repeat_fits": 24},
          "checks": checks, "directly_recomputed_local_metrics": table,
          "not_created": ["new candidate", "competition submission", "official reevaluation"]}
(ROOT / "VERIFIED_EVIDENCE.json").write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(json.dumps({"metric_table": table, "checks": {k: v for k, v in checks.items() if k != "r25_current_cached_predictions"},
                  "r25_cached_rows": r25_rows}, ensure_ascii=False, indent=2))
