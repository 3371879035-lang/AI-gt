"""Round22: fixed evaluation of two Round21 rg12 experts.

No fitting occurs. Cached held-out predictions from Round21 are averaged with
the six frozen ProductTime experts and compared to the exact frozen T2 base6
parent on the three local development folds.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE = ROOT / "pool"
head = SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns = {"__name__": "round22_rg12_ensemble"}
exec(compile(head, str(SRC), "exec"), ns)

FOLDS = ("dev0", "dev1", "dev2")
BASE_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)
FRESH_SEEDS = (260957, 260958)
OUT = ROOT / "round22_rg12_ensemble.json"
LOG = ROOT / "round22_stdout.log"


def say(msg):
    line = str(msg)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    rows = []
    say("ROUND22 start fixed cached ensemble; no training comparison=LOCAL_BASE6_ONLY")
    for fold in FOLDS:
        tr, va = ns["FOLDS"][fold]
        y = np.asarray(ns["Y"][va, 1], dtype=float)
        mdv2 = np.asarray(ns["MDV2"][fold], dtype=float)
        parent_experts = [np.asarray(ns["cached_time"]("base", s, fold), dtype=float) for s in BASE_SEEDS]
        fresh = []
        cached_meta = []
        for seed in FRESH_SEEDS:
            p = CACHE / f"round21_rg12__{seed}__{fold}.npz"
            if not p.exists():
                raise FileNotFoundError(p)
            with np.load(p, allow_pickle=False) as z:
                pred = np.asarray(z["time"], dtype=float)
                selected = int(z["selected_epochs"])
                actual = int(z["actual_epochs"])
                minimum = int(z["minimum_epochs"])
            if selected < 80 or not np.isfinite(pred).all() or (pred <= 0).any():
                raise ValueError(f"invalid cached member seed={seed} fold={fold}")
            fresh.append(pred)
            cached_meta.append({"seed": seed, "selected_epochs": selected,
                                "actual_epochs": actual, "minimum_epochs": minimum})
        parent = 0.5 * mdv2 + 0.5 * np.mean(parent_experts, axis=0)
        candidate = 0.5 * mdv2 + 0.5 * np.mean(parent_experts + fresh, axis=0)
        ep, ec = np.abs(y - parent), np.abs(y - candidate)
        p_w = float(ep.sum() / np.abs(y).sum())
        c_w = float(ec.sum() / np.abs(y).sum())
        row = {"fold": fold, "candidate": "base6_plus_rg12_seed260957_seed260958_equal",
               "score_delta_vs_base6": float(50 * (p_w - c_w)),
               "mae_delta_vs_base6": float(ec.mean() - ep.mean()),
               "parent_time_wmape": p_w, "candidate_time_wmape": c_w,
               "selected_epochs": cached_meta, "finite": bool(np.isfinite(candidate).all()),
               "positive": bool((candidate > 0).all()), "count": int(len(y))}
        rows.append(row)
        say(f"ROUND22 {fold} score_delta={row['score_delta_vs_base6']:+.9f} mae_delta={row['mae_delta_vs_base6']:+.9f} selected={cached_meta}")
    ds = [r["score_delta_vs_base6"] for r in rows]
    result = {"round": "22", "proposal": str(ROOT / "ROUND22_PROPOSAL.json"),
              "rows": rows, "summary": {"fold_deltas": ds, "mean": float(np.mean(ds)),
              "worst_fold": float(min(ds)), "all_fold_positive": bool(all(x > 0 for x in ds)),
              "valid": bool(all(r["finite"] and r["positive"] for r in rows))},
              "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; no official score/test labels.",
              "no_training": True, "no_zip": True, "no_test_labels": True,
              "no_official_score": True, "no_rl": True}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    say("ROUND22 done; no candidate ZIP created")


if __name__ == "__main__":
    main()
