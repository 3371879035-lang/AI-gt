"""代理增强回放模拟器：对未揭示 cell 用代理模型预测分数（含不确定性），让策略选择产生差异。"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def build_surrogate_grid(nodes, extra_depth=4):
    """nodes: [{'family','vec','score','order'}] -> grid[(branch,attempt)] = (mean,std)."""
    branches = sorted({n["family"] for n in nodes})
    grid = {}
    for b in branches:
        rows = sorted([n for n in nodes if n["family"] == b], key=lambda n: n["order"])
        y = np.array([n["score"] for n in rows], dtype=float)
        if len(rows) >= 3 and len(rows[0]["vec"]) > 0:
            X = np.array([[i] + list(n["vec"]) for i, n in enumerate(rows)], dtype=float)
            m = RandomForestRegressor(n_estimators=80, min_samples_leaf=2, random_state=0).fit(X, y)
            for a in range(len(rows) + extra_depth):
                xx = np.array([[a] + list(rows[min(a, len(rows) - 1)]["vec"])], dtype=float)
                pr = np.array([t.predict(xx)[0] for t in m.estimators_])
                grid[(b, a)] = (float(pr.mean()), float(pr.std()))
        else:
            for a in range(len(rows) + extra_depth):
                grid[(b, a)] = (float(y[min(a, len(y) - 1)]) if len(y) else 90.0, 2.0)
    return grid, branches

def simulate(policy, grid, branches, budget=12, k=3, W=3, lam=0.5, unc_penalty=0.5):
    import math
    observed, probes, eff = {}, 0, 0
    curve, best = [], -1e9
    max_possible = max([v[0] for v in grid.values()] or [100.0])
    while probes < budget:
        depth = {b: max([a for (bb, a) in observed if bb == b] + [-1]) + 1 for b in branches}
        acts = policy.select(observed, branches, depth, k)[:max(1, min(k, budget - probes))]
        eff += math.ceil(len(acts) / W)
        for _, b in acts:
            probes += 1
            nxt = max([a for (bb, a) in observed if bb == b] + [-1]) + 1
            if (b, nxt) in grid:
                mean, std = grid[(b, nxt)]
                val = mean - unc_penalty * std
                observed[(b, nxt)] = val
                best = max(best, val)
            curve.append(best)
    curve = np.array([max(0.0, c) for c in curve], dtype=float)
    auc = float(np.mean(curve / max(1e-9, max_possible))) if len(curve) else 0.0
    penalty = eff / max(1, probes)
    return {"reward": round(auc - lam * penalty, 6), "auc": round(auc, 6),
            "parallel_penalty": round(penalty, 6), "probes": probes}

def replay_worlds(nodes, seeds=(0, 1, 2, 3, 4), frac=0.75):
    import random
    worlds = []
    for sd in seeds:
        rng = random.Random(sd)
        sub = [n for n in nodes if rng.random() < frac]
        if len(sub) >= 6:
            worlds.append(build_surrogate_grid(sub))
    return worlds