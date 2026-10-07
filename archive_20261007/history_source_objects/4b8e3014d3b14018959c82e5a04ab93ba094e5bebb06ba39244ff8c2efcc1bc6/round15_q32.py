"""Round15: q32 auxiliary-quantile seed confirmation.

This is a single pre-registered configuration: inherited BASE recipe with
mode=auxiliary_quantiles, aux_weight=.2, width=32 and depth=2. It trains only
fresh seeds 260945/260946 and compares exact held-out local development-fold
Time WMAPE deltas against the frozen T2 base6 parent. Official leaderboard
scores, test labels, ZIPs, uploads, and RL are excluded.
"""
from pathlib import Path
import json
import numpy as np

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
src_text = SRC.read_text(encoding="utf-8")
head = src_text.split("T0 = time.time()")[0]
ns = {"__name__": "round15_q32"}
exec(compile(head, str(SRC), "exec"), ns)

ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
OUT = ROOT / "round15_q32.json"
PROPOSAL = ROOT / "ROUND15_PROPOSAL.json"
FOLDS = ("dev0", "dev1", "dev2")
SEEDS = (260945, 260946)
BASE_MEMBERS = [("base", s) for s in (260927, 260928, 260931, 260932, 260933, 260934)]
BASE_RECIPE = ns["BASE"]

def cfg15(tag):
    if tag != "q32":
        raise KeyError(tag)
    r = json.loads(json.dumps(BASE_RECIPE))
    r["mode"] = "auxiliary_quantiles"
    r["aux_weight"] = 0.2
    r["width"] = 32
    r["depth"] = 2
    r["backbone"] = "additive"
    r["pair_names"] = json.loads(json.dumps(ns["P0"]))
    return r

ns["cfg"] = cfg15
CONFIG = ("q32",)
ns["say"]("ROUND15 start config=%s seeds=%s workers=%s comparison=LOCAL_BASE6_ONLY" % (CONFIG, SEEDS, ns["WORKERS"]))
ok, bad = ns["ensure_pool"](CONFIG, SEEDS, folds=FOLDS)
ns["say"]("ROUND15 fits ok=%d bad=%d" % (ok, bad))
if bad:
    raise RuntimeError("Round15 fit failures: %d" % bad)

members = BASE_MEMBERS + [("q32", s) for s in SEEDS]
rows = []
for fold in FOLDS:
    y = np.asarray(ns["Y"][ns["FOLDS"][fold][1]][:, 1], dtype=float)
    parent = ns["pred_of"](BASE_MEMBERS, fold)
    pred = ns["pred_of"](members, fold)
    parent_err = np.abs(y - parent)
    err = np.abs(y - pred)
    rows.append({
        "fold": fold,
        "candidate": "base6_plus_q32_fresh2",
        "members": [list(m) for m in members],
        "parent_time_wmape": float(parent_err.sum() / np.abs(y).sum()),
        "candidate_time_wmape": float(err.sum() / np.abs(y).sum()),
        "score_delta_vs_base6": float(50.0 * (parent_err.sum() - err.sum()) / np.abs(y).sum()),
        "mae_delta_vs_base6": float(err.mean() - parent_err.mean()),
        "finite": bool(np.isfinite(pred).all()),
        "positive": bool((pred > 0).all()),
        "count": int(pred.size),
    })
deltas = [float(r["score_delta_vs_base6"]) for r in rows]
summary = {
    "candidate": "base6_plus_q32_fresh2",
    "folds": [r["fold"] for r in rows],
    "fold_local_exact_score_deltas_vs_base6": deltas,
    "mean_local_exact_score_delta_vs_base6": float(np.mean(deltas)),
    "all_fold_positive": bool(all(d > 0 for d in deltas)),
    "valid": bool(all(r["finite"] and r["positive"] and r["count"] > 0 for r in rows)),
    "promotable": False,
}
result = {
    "round": 15,
    "proposal": str(PROPOSAL),
    "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; all comparisons are against local historical parent records, never official scores.",
    "parent": [list(x) for x in BASE_MEMBERS],
    "recipe_inheritance": {
        "base_recipe": "frozen BASE from structural_dream_20260927_r03_submission/CANDIDATES.json",
        "mode": "auxiliary_quantiles",
        "aux_weight": 0.2,
        "width": 32,
        "depth": 2,
        "backbone": "additive",
        "pair_names": ns["P0"],
        "seeds": list(SEEDS),
        "changed_fields": ["mode", "aux_weight", "width"],
    },
    "rows": rows,
    "summaries": [summary],
    "no_zip": True,
    "no_test_labels": True,
    "no_official_score": True,
    "no_rl": True,
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
for row in rows:
    ns["say"]("ROUND15 %s %s score_delta=%+.9f mae_delta=%+.9f wmape=%0.9f" % (row["fold"], row["candidate"], row["score_delta_vs_base6"], row["mae_delta_vs_base6"], row["candidate_time_wmape"]))
ns["say"]("ROUND15 SUMMARY %s deltas=%s mean=%+.9f all_fold_positive=%s; local-only; no ZIP" % (summary["candidate"], summary["fold_local_exact_score_deltas_vs_base6"], summary["mean_local_exact_score_delta_vs_base6"], summary["all_fold_positive"]))
ns["say"]("ROUND15 done; no candidate ZIP created")
