"""Round14: pre-registered auxiliary-quantile duration experts.

The only comparison is exact held-out local development-fold Time WMAPE delta
versus the frozen T2 base6 parent. Official leaderboard scores are never read,
used, inferred, or subtracted. No test labels, ZIP, upload, or RL.
"""
from pathlib import Path
import json
import numpy as np

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
src_text = SRC.read_text(encoding="utf-8")
head = src_text.split("T0 = time.time()")[0]
ns = {"__name__": "round14_quantile"}
exec(compile(head, str(SRC), "exec"), ns)

ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
OUT = ROOT / "round14_quantile.json"
PROPOSAL = ROOT / "ROUND14_PROPOSAL.json"
FOLDS = ("dev0", "dev1", "dev2")
SEEDS = (260943, 260944)
BASE_MEMBERS = [("base", s) for s in (260927, 260928, 260931, 260932, 260933, 260934)]
BASE_RECIPE = ns["BASE"]


def cfg14(tag):
    r = json.loads(json.dumps(BASE_RECIPE))
    r["mode"] = "auxiliary_quantiles"
    r["aux_weight"] = 0.2
    r["depth"] = 2
    r["backbone"] = "additive"
    r["pair_names"] = json.loads(json.dumps(ns["P0"]))
    if tag == "q32":
        r["width"] = 32
    elif tag == "q20":
        r["width"] = 20
    else:
        raise KeyError(tag)
    return r

ns["cfg"] = cfg14
CONFIGS = ("q32", "q20")
ns["say"]("ROUND14 start configs=%s seeds=%s workers=%s comparison=LOCAL_BASE6_ONLY" % (CONFIGS, SEEDS, ns["WORKERS"]))
ok, bad = ns["ensure_pool"](CONFIGS, SEEDS, folds=FOLDS)
ns["say"]("ROUND14 fits ok=%d bad=%d" % (ok, bad))
if bad:
    raise RuntimeError("Round14 fit failures: %d" % bad)

plans = {
    "base6_plus_q32_fresh2": BASE_MEMBERS + [("q32", s) for s in SEEDS],
    "base6_plus_q20_fresh2": BASE_MEMBERS + [("q20", s) for s in SEEDS],
}
rows = []
for fold in FOLDS:
    y = np.asarray(ns["Y"][ns["FOLDS"][fold][1]][:, 1], dtype=float)
    parent = ns["pred_of"](BASE_MEMBERS, fold)
    parent_err = np.abs(y - parent)
    parent_wmape = float(parent_err.sum() / np.abs(y).sum())
    for label, members in plans.items():
        pred = ns["pred_of"](members, fold)
        err = np.abs(y - pred)
        rows.append({
            "fold": fold,
            "candidate": label,
            "members": [list(m) for m in members],
            "parent_time_wmape": parent_wmape,
            "candidate_time_wmape": float(err.sum() / np.abs(y).sum()),
            "score_delta_vs_base6": float(50.0 * (parent_err.sum() - err.sum()) / np.abs(y).sum()),
            "mae_delta_vs_base6": float(err.mean() - parent_err.mean()),
            "finite": bool(np.isfinite(pred).all()),
            "positive": bool((pred > 0).all()),
            "count": int(pred.size),
        })

summaries = []
for label in plans:
    chosen = [r for r in rows if r["candidate"] == label]
    deltas = [float(r["score_delta_vs_base6"]) for r in chosen]
    summaries.append({
        "candidate": label,
        "folds": [r["fold"] for r in chosen],
        "fold_local_exact_score_deltas_vs_base6": deltas,
        "mean_local_exact_score_delta_vs_base6": float(np.mean(deltas)),
        "all_fold_positive": bool(all(d > 0 for d in deltas)),
        "valid": bool(all(r["finite"] and r["positive"] and r["count"] > 0 for r in chosen)),
        "promotable": False,
    })

result = {
    "round": 14,
    "proposal": str(PROPOSAL),
    "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; all comparisons are against local historical parent records, never official scores.",
    "parent": [list(x) for x in BASE_MEMBERS],
    "recipe_inheritance": {
        "base_recipe": "frozen BASE from structural_dream_20260927_r03_submission/CANDIDATES.json",
        "mode": "auxiliary_quantiles",
        "aux_weight": 0.2,
        "backbone": "additive",
        "pair_names": ns["P0"],
        "depth": 2,
        "widths": [32, 20],
        "seeds": list(SEEDS),
        "changed_fields": ["mode", "aux_weight", "width"],
    },
    "rows": rows,
    "summaries": summaries,
    "no_zip": True,
    "no_test_labels": True,
    "no_official_score": True,
    "no_rl": True,
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
for row in rows:
    ns["say"](
        "ROUND14 %s %s score_delta=%+.9f mae_delta=%+.9f wmape=%0.9f"
        % (row["fold"], row["candidate"], row["score_delta_vs_base6"], row["mae_delta_vs_base6"], row["candidate_time_wmape"])
    )
for summary in summaries:
    ns["say"](
        "ROUND14 SUMMARY %s deltas=%s mean=%+.9f all_fold_positive=%s; local-only; no ZIP"
        % (summary["candidate"], summary["fold_local_exact_score_deltas_vs_base6"], summary["mean_local_exact_score_delta_vs_base6"], summary["all_fold_positive"])
    )
ns["say"]("ROUND14 done; no candidate ZIP created")
