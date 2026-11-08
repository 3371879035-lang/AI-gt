"""搜索策略基准：DreamRSI vs 固定策略 vs 轮转，匹配预算比较。"""
from __future__ import annotations
import json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from . import space, ledger as ledger_mod, surrogate
from .engine import load_data, evaluate, liveness
import cv

FIXED = [
    {"family": "catboost", "loss": "MAE", "depth": 3, "iterations": 700, "lr": 0.035, "l2": 10, "bags": 10, "ratios": 1, "window": 14, "target_transform": "raw"},
    {"family": "catboost", "loss": "RMSE", "depth": 5, "iterations": 900, "lr": 0.03, "l2": 10, "bags": 10, "ratios": 1, "window": 14, "target_transform": "raw"},
    {"family": "rff_gp", "loss": "MAE", "depth": 3, "iterations": 700, "lr": 0.035, "l2": 10, "bags": 1, "ratios": 1, "window": 14, "target_transform": "raw"},
]

def controller(name, led, rng, dream, n):
    if name == "dream":
        if len(led.nodes) < 5:
            return [space.sample(rng) for _ in range(n)]
        dream.fit(led)
        return dream.propose(led, n=n, rng=rng)
    if name == "fixed":
        i = len(led.nodes)
        return [FIXED[(i + k) % len(FIXED)] for k in range(n)]
    fams = space.SPACE["family"]
    out = []
    for k in range(n):
        c = space.sample(rng); c["family"] = fams[(len(led.nodes) + k) % len(fams)]
        out.append(c)
    return out

def run(data_dir, budget=6, n_per_batch=3, folds_n=3, seed=891, out="runs/bench"):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    D = load_data(data_dir)
    folds = cv.make_folds(len(D["Xtr"]), mode="random", n_splits=folds_n, seed=seed + 7)
    summary = {}
    for name in ("dream", "fixed", "round_robin"):
        led = ledger_mod.Ledger(None); dream = surrogate.DreamSurrogate(seed=seed); rng = random.Random(seed)
        dup = 0; t0 = time.time()
        while len(led.nodes) < budget:
            cands = controller(name, led, rng, dream, min(n_per_batch, budget - len(led.nodes)))
            for cfg in cands:
                if led.is_duplicate(cfg):
                    dup += 1; continue
                if not liveness(cfg, D)["ok"]:
                    continue
                try:
                    met = evaluate(cfg, D, folds)
                    led.add(ledger_mod.Node(node_id=space.key(cfg), cfg=cfg, batch=len(led.nodes),
                                            status="accepted", metrics=met, wall=met["wall"]))
                except Exception:
                    pass
        summary[name] = {"best": led.frontier()["score"], "evals": len([n for n in led.nodes if n.status == "accepted"]),
                         "duplicates": dup, "seconds": round(time.time() - t0, 1), "cfg": led.frontier()["cfg"]}
        print(f"[{name}] {summary[name]}", flush=True)
    (out / "benchmark.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True)
    ap.add_argument("--budget", type=int, default=6); ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=891); ap.add_argument("--out", default="runs/bench")
    a = ap.parse_args(); run(a.data_dir, a.budget, 3, a.folds, a.seed, a.out)