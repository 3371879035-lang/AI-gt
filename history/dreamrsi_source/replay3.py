"""Recipe 级回放：候选池 = 已实现配方 + 代理"梦"出的新配方，策略直接在配方上选点。"""
from __future__ import annotations
import math, random
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from . import space

def build_pool(nodes, n_per_family=40, seed=0):
    rng = random.Random(seed)
    pool = [{"family": n["family"], "vec": n["vec"], "score": float(n["score"]), "std": 0.0,
             "source": "realized", "order": n["order"]} for n in nodes]
    if len(nodes) >= 8:
        X = np.array([n["vec"] for n in nodes], dtype=float)
        y = np.array([n["score"] for n in nodes], dtype=float)
        m = RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=seed).fit(X, y)
        for fam in space.SPACE["family"]:
            for _ in range(n_per_family):
                cfg = space.sample(rng); cfg["family"] = fam
                v = np.array(space.to_vector(cfg), dtype=float)[None, :]
                pr = np.array([t.predict(v)[0] for t in m.estimators_])
                pool.append({"family": fam, "vec": space.to_vector(cfg), "score": float(pr.mean()),
                             "std": float(pr.std()), "source": "dream", "cfg": cfg})
    best_real = max([p["score"] for p in pool if p["source"] == "realized"] or [100.0])
    for p in pool:
        if p["source"] == "dream":
            p["score"] = min(p["score"], best_real - 0.25)   # 靶心唯一：只有真实最优能打满
    return pool

def _pick(policy, pool, probed, k):
    """策略只能看到已揭示的分数；未揭示候选按家族先验 + beta*不确定性排序（不偷看真值）。"""
    cand = [i for i in range(len(pool)) if i not in probed]
    if not cand: return []
    fam_count, fam_sum = {}, {}
    for i in probed:
        f = pool[i]["family"]
        fam_count[f] = fam_count.get(f, 0) + 1
        fam_sum[f] = fam_sum.get(f, 0.0) + pool[i]["score"]
    glob = (sum(fam_sum.values()) / max(1, len(probed))) if probed else 90.0
    def prior(i):
        f = pool[i]["family"]
        return fam_sum[f] / fam_count[f] if fam_count.get(f) else glob
    def val(i):
        return prior(i) + policy.beta * pool[i]["std"] + (0.05 if fam_count.get(pool[i]["family"], 0) == 0 else 0.0)
    if getattr(policy, "template", "") == "dsl":
        import random as _r
        if len(probed) >= getattr(policy, "stop_after", 10**9):
            return []
        fams = sorted(set(pool[i]["family"] for i in cand))
        w = getattr(policy, "weights", {}) or {}
        tot = sum(w.values()) or 1.0
        n = max(1, len(probed))
        deficit = {f: (w.get(f, 1.0 / max(1, len(fams))) / tot) * n - fam_count.get(f, 0) for f in fams}
        rng = _r.Random(policy.seed + len(probed))
        fam = min(fams, key=lambda f: fam_count.get(f, 0)) if rng.random() < getattr(policy, "recovery", 0.0) else max(deficit, key=deficit.get)
        sub = [i for i in cand if pool[i]["family"] == fam] or cand
        order = sorted(sub, key=lambda i: -(prior(i) + policy.beta * pool[i]["std"]))
        return order[:k]
    if policy.template == "ucb":
        order = sorted(cand, key=lambda i: -val(i))
    elif policy.template == "lineage":
        best_fam = max(set(pool[i]["family"] for i in cand), key=lambda f: (fam_sum.get(f, 0) / fam_count[f]) if fam_count.get(f) else -1e9)
        order = sorted(cand, key=lambda i: (pool[i]["family"] != best_fam, -val(i)))
    elif policy.template == "rotate":
        order = sorted(cand, key=lambda i: (fam_count.get(pool[i]["family"], 0), -val(i)))
    else:
        least = min(set(pool[i]["family"] for i in cand), key=lambda f: fam_count.get(f, 0))
        exploit_pool = [i for i in cand if pool[i]["family"] == max(set(pool[i]["family"] for i in cand), key=lambda f: (fam_sum.get(f, 0) / fam_count[f]) if fam_count.get(f) else -1e9)]
        e1 = max(exploit_pool, key=val)
        e2 = min([i for i in cand if pool[i]["family"] == least], key=lambda i: -pool[i]["std"])
        e3 = max(cand, key=lambda i: pool[i]["std"])
        order = [e1] + [i for i in (e2, e3) if i != e1] + sorted(cand, key=lambda i: -val(i))
    out = []
    for i in order:
        if i not in out: out.append(i)
    return out[:k]

def simulate(policy, pool, budget=12, k=3, W=3, lam=0.5):
    probed, probes, eff = {}, 0, 0
    curve, best = [], -1e9
    max_possible = max([p["score"] for p in pool] or [100.0])
    while probes < budget:
        picks = _pick(policy, pool, probed, min(k, budget - probes))
        if not picks: break
        eff += math.ceil(len(picks) / W)
        for i in picks:
            p = pool[i]; probed[i] = p["score"]
            probes += 1
            val = p["score"] - 0.5 * p["std"] if p["source"] == "dream" else p["score"]
            best = max(best, val)
            curve.append(best)
    vals = sorted([v for v in probed.values()], reverse=True)
    topk = vals[:min(3, len(vals))]
    topk_mean = float(np.mean(topk)) if topk else 0.0
    scale = max(1e-6, (max(p["score"] for p in pool) - min(p["score"] for p in pool)))
    target = max([p["score"] for p in pool if p["source"] == "realized"] or [topk_mean])
    regret = max(0.0, target - (max(vals) if vals else 0.0))
    # 主奖励：找回的 top-3 平均质量（连续、对"探到哪些配方"敏感）；辅以 regret 与并行惩罚
    reward = 1.0 - regret / scale - 0.15 * (eff / max(1, probes)) - 0.02 * (budget - probes) / max(1, budget)
    return {"reward": round(reward, 6), "top3_mean": round(topk_mean, 4), "regret": round(regret, 4),
            "parallel_penalty": round(eff / max(1, probes), 6), "probes": probes}

def replay_worlds(nodes, seeds=(0, 1, 2, 3, 4), frac=0.75, n_per_family=40):
    import random
    worlds = []
    for sd in seeds:
        rng = random.Random(sd)
        sub = [n for n in nodes if rng.random() < frac]
        if len(sub) >= 6:
            worlds.append(build_pool(sub, n_per_family=n_per_family, seed=sd))
    return worlds