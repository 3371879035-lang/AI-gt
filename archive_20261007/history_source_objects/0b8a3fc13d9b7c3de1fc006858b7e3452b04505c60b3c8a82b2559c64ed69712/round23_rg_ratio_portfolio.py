"""Round23: fixed portfolio evaluation from cached predictions only.

No fitting is performed.  Two pre-registered portfolios append cached
Round21 rg12 members and Round18 ratio members to the six frozen T2 experts.
Held-out targets are used only for the final local development-fold score,
never to fit or choose any weights.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np

SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE = ROOT / "pool"
head = SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns = {"__name__": "round23_rg_ratio_portfolio"}
exec(compile(head, str(SRC), "exec"), ns)

FOLDS = ("dev0", "dev1", "dev2")
BASE_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)
OUT = ROOT / "round23_rg_ratio_portfolio.json"
LOG = ROOT / "round23_stdout.log"


def say(msg: str):
    line = str(msg)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def cached_ratio(tag: str, seed: int, fold: str):
    path = CACHE / f"round18_ratio__{tag}__{seed}__{fold}.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        ratio = np.asarray(z["ratio"], dtype=float)
        anchor = np.asarray(z["anchor_valid"], dtype=float)
        selected = int(z["selected_epochs"])
        minimum = int(z["minimum_epochs"])
    if selected < minimum or selected <= 0:
        raise ValueError(f"invalid ratio selector {path}: {selected} < {minimum}")
    expert = anchor * ratio
    if not np.isfinite(expert).all() or (expert <= 0).any():
        raise ValueError(f"invalid ratio prediction {path}")
    return expert, {"path": str(path), "selected_epochs": selected, "minimum_epochs": minimum}


def cached_rg(seed: int, fold: str):
    path = CACHE / f"round21_rg12__{seed}__{fold}.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        pred = np.asarray(z["time"], dtype=float)
        selected = int(z["selected_epochs"])
        minimum = int(z["minimum_epochs"])
    if selected < minimum or selected <= 0:
        raise ValueError(f"invalid rg selector {path}: {selected} < {minimum}")
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError(f"invalid rg prediction {path}")
    return pred, {"path": str(path), "selected_epochs": selected, "minimum_epochs": minimum}


def evaluate_portfolio(name, extras, fold, y, mdv2, parent_experts):
    parent = 0.5 * mdv2 + 0.5 * np.mean(parent_experts, axis=0)
    candidate = 0.5 * mdv2 + 0.5 * np.mean(parent_experts + [x[0] for x in extras], axis=0)
    ep = np.abs(y - parent)
    ec = np.abs(y - candidate)
    p_w = float(ep.sum() / np.abs(y).sum())
    c_w = float(ec.sum() / np.abs(y).sum())
    row = {
        "fold": fold,
        "candidate": name,
        "score_delta_vs_base6": float(50.0 * (p_w - c_w)),
        "mae_delta_vs_base6": float(ec.mean() - ep.mean()),
        "parent_time_wmape": p_w,
        "candidate_time_wmape": c_w,
        "finite": bool(np.isfinite(candidate).all()),
        "positive": bool((candidate > 0).all()),
        "count": int(len(y)),
        "extras": [meta for _, meta in extras],
    }
    return row


def main():
    say("ROUND23 start fixed cached rg12+ratio portfolio; no training comparison=LOCAL_BASE6_ONLY")
    rows = []
    for fold in FOLDS:
        _, va = ns["FOLDS"][fold]
        y = np.asarray(ns["Y"][va, 1], dtype=float)
        mdv2 = np.asarray(ns["MDV2"][fold], dtype=float)
        parent_experts = [np.asarray(ns["cached_time"]("base", s, fold), dtype=float) for s in BASE_SEEDS]
        rg = [cached_rg(s, fold) for s in (260957, 260958)]
        ratio32 = cached_ratio("ratio32", 260952, fold)
        ratio16 = cached_ratio("ratio16", 260951, fold)
        for name, extras in (
            ("base6_plus_rg12_2seed_plus_ratio32", rg + [ratio32]),
            ("base6_plus_rg12_2seed_plus_ratio32_ratio16", rg + [ratio32, ratio16]),
        ):
            row = evaluate_portfolio(name, extras, fold, y, mdv2, parent_experts)
            rows.append(row)
            say(f"ROUND23 {fold} {name} score_delta={row['score_delta_vs_base6']:+.9f} mae_delta={row['mae_delta_vs_base6']:+.9f}")
    summary = {}
    for name in sorted({r["candidate"] for r in rows}):
        rr = [r for r in rows if r["candidate"] == name]
        ds = [r["score_delta_vs_base6"] for r in rr]
        summary[name] = {
            "fold_deltas": ds,
            "mean": float(np.mean(ds)),
            "worst_fold": float(min(ds)),
            "all_fold_positive": bool(all(x > 0 for x in ds)),
            "valid": bool(all(r["finite"] and r["positive"] for r in rr)),
        }
    result = {
        "round": "23",
        "proposal": str(ROOT / "ROUND23_PROPOSAL.json"),
        "rows": rows,
        "summary": summary,
        "comparison_boundary": "LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; no official score/test labels.",
        "no_training": True,
        "no_zip": True,
        "no_test_labels": True,
        "no_official_score": True,
        "no_rl": True,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    say("ROUND23 done; no candidate ZIP created")


if __name__ == "__main__":
    main()
