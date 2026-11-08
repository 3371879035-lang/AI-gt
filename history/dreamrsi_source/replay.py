"""回放模拟器：用账本构成 branch×attempt 网格，零成本评估策略的选点序列。"""
from __future__ import annotations
import math
import numpy as np

def build_grid(nodes):
    """nodes: [(family, score, order)] -> grid {(branch, attempt): score}, branches, depth。"""
    by = {}
    for fam, score, order in sorted(nodes, key=lambda t: t[2]):
        by.setdefault(fam, []).append(score)
    grid, depth = {}, {}
    for fam, scores in by.items():
        for i, s in enumerate(scores):
            grid[(fam, i)] = s
        depth[fam] = len(scores)
    return grid, sorted(by), depth

def simulate(policy, grid, branches, depth, budget=12, k=3, W=3, lam=0.5):
    """在冻结网格上回放策略；未揭示的 cell 记为 miss。返回 reward 组件。"""
    observed = {}
    probes, eff_rounds = 0, 0
    curve, best = [], -1e9
    while probes < budget:
        acts = policy.select(observed, branches, {b: max([a for (bb, a) in observed if bb == b] + [-1]) + 1 for b in branches}, k)
        acts = acts[:max(1, min(k, budget - probes))]
        eff_rounds += math.ceil(len(acts) / W)
        for act, b in acts:
            probes += 1
            nxt = max([a for (bb, a) in observed if bb == b] + [-1]) + 1
            cell = (b, nxt)
            if cell in grid:
                observed[cell] = grid[cell]; best = max(best, grid[cell])
            curve.append(best)
    curve = np.array([c if c > -1e8 else 0.0 for c in curve], dtype=float)
    denom = max(1e-9, curve.max())
    auc = float(np.mean(curve / denom)) if len(curve) else 0.0
    penalty = eff_rounds / max(1, probes)
    return {"reward": round(auc - lam * penalty, 6), "auc": round(auc, 6),
            "parallel_penalty": round(penalty, 6), "probes": probes}

def replay_worlds(ledger_nodes, seeds=(0, 1, 2), frac=0.8):
    """用 bootstrap 子账本构造多个 replay world（论文的 t 个固定历史）。"""
    import random
    worlds = []
    for sd in seeds:
        rng = random.Random(sd)
        sub = [n for n in ledger_nodes if rng.random() < frac]
        if len(sub) >= 4:
            worlds.append(build_grid(sub))
    return worlds