"""Round13: pre-registered bivariate interaction confirmation.

Each candidate keeps the frozen T2 additive recipe and P0 pair declarations,
changes only the declared pair interaction to low-capacity bivariate channels,
and uses fresh seeds. Scores are exact held-out local development deltas against
the frozen base6 T2 proxy. This script never reads test labels or creates a ZIP.
"""
from pathlib import Path
import json
import numpy as np

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
text = SRC.read_text(encoding="utf-8")
head = text.split("T0 = time.time()")[0]
ns = {"__name__": "round13_bivariate"}
exec(compile(head, str(SRC), "exec"), ns)

BASE_CFG = ns["cfg"]
P0 = ns["P0"]


def cfg13(tag):
    recipe = BASE_CFG("base")
    # BASE_CFG already carries additive backbone, P0, depth=2, and all frozen
    # recipe fields. Only the pre-registered width/interaction are changed.
    if tag == "biv12":
        recipe["width"] = 12
    elif tag == "biv20":
        recipe["width"] = 20
    else:
        raise KeyError(tag)
    recipe["backbone"] = "additive"
    recipe["depth"] = 2
    recipe["pair_names"] = json.loads(json.dumps(P0))
    recipe["interaction_kind"] = "bivariate"
    return recipe


ns["cfg"] = cfg13
CONFIGS = ["biv12", "biv20"]
SEEDS = [260941, 260942]
FOLDS = ("dev0", "dev1", "dev2")
OUT = ns["ROOT"] / "round13_bivariate.json"
PROPOSAL = ns["ROOT"] / "ROUND13_PROPOSAL.json"

ns["say"]("ROUND13 start configs=%s seeds=%s workers=%s" % (CONFIGS, SEEDS, ns["WORKERS"]))
ok, bad = ns["ensure_pool"](CONFIGS, SEEDS, folds=FOLDS)
ns["say"]("ROUND13 fits ok=%d bad=%d" % (ok, bad))
if bad:
    raise RuntimeError("Round13 fit failures: %d" % bad)

base_members = [("base", s) for s in (260927, 260928, 260931, 260932, 260933, 260934)]
plans = {
    "base6_plus_biv12_fresh2": base_members + [("biv12", s) for s in SEEDS],
    "base6_plus_biv20_fresh2": base_members + [("biv20", s) for s in SEEDS],
}

rows = []
for fold in FOLDS:
    y = ns["Y"][ns["FOLDS"][fold][1]][:, 1]
    parent = ns["pred_of"](base_members, fold)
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
    deltas = [r["score_delta_vs_base6"] for r in chosen]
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
    "round": 13,
    "proposal": str(PROPOSAL),
    "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; no official score used or inferred.",
    "parent": base_members,
    "recipe_inheritance": {
        "base_recipe": "frozen BASE from structural_dream_20260927_r03_submission/CANDIDATES.json",
        "backbone": "additive",
        "pair_names": P0,
        "depth": 2,
        "changed_fields": ["width", "interaction_kind"],
        "interaction_kind": "bivariate",
        "widths": [12, 20],
        "seeds": SEEDS,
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
        "ROUND13 %s %s score_delta=%+.9f mae_delta=%+.9f wmape=%0.9f"
        % (row["fold"], row["candidate"], row["score_delta_vs_base6"], row["mae_delta_vs_base6"], row["candidate_time_wmape"])
    )
for summary in summaries:
    ns["say"](
        "ROUND13 SUMMARY %s deltas=%s mean=%+.9f all_fold_positive=%s; no ZIP"
        % (summary["candidate"], summary["fold_local_exact_score_deltas_vs_base6"], summary["mean_local_exact_score_delta_vs_base6"], summary["all_fold_positive"])
    )
ns["say"]("ROUND13 done; no candidate ZIP created")
