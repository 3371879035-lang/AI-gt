"""DreamRSI + RRSI 统一框架（本地、离线、可复现、合规）。

公共接口：
  ReplaySimulator  —— 历史→回放世界；策略在"只看已揭示信息"的约束下选点；top-k 找回质量奖励
  RRSI             —— 退火编辑预算 / 噪声下限 / 成本规则 / 泄漏筛查 / 结构剪枝
  DreamRSI         —— 在线探索 → 回放 → 做梦选策略 → 部署的闭环编排器
  Executor         —— 任何实现 evaluate(recipe)->metrics 的执行器（模型训练、竞赛管线等）

用法：
  sim = DreamRSI(executor=my_pipeline, sampler=my_space.sample_many, policies=my_policies)
  curve = sim.run(rounds=4, probes_per_round=8)
"""
from __future__ import annotations
import json, math, random, time
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from . import space
from .ledger import Ledger, Node

class ReplaySimulator:
    """把发现历史变成可回放世界；策略只能看已揭示分数（不偷看真值）。"""
    def __init__(self, n_per_family=40, seeds=(0, 1, 2, 3, 4), frac=0.75, lam=0.15, topk=3):
        self.n_per_family, self.seeds, self.frac, self.lam, self.topk = n_per_family, seeds, frac, lam, topk

    def _make_pool(self, nodes, seed):
        rng = random.Random(seed)
        pool = [{"family": n["family"], "vec": n["vec"], "score": float(n["score"]), "std": 0.0,
                 "source": "realized", "order": n["order"]} for n in nodes]
        if len(pool) >= 8:
            X = np.array([p["vec"] for p in pool]); y = np.array([p["score"] for p in pool])
            m = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=seed).fit(X, y)
            for fam in sorted({p["family"] for p in pool}):
                for _ in range(self.n_per_family):
                    cfg = space.sample(rng); cfg["family"] = fam
                    v = np.array(space.to_vector(cfg))[None, :]
                    pr = np.array([t.predict(v)[0] for t in m.estimators_])
                    pool.append({"family": fam, "vec": space.to_vector(cfg), "score": float(pr.mean()),
                                 "std": float(pr.std()), "source": "dream", "cfg": cfg})
        best_real = max([p["score"] for p in pool if p["source"] == "realized"] or [100.0])
        for p in pool:
            if p["source"] == "dream":
                p["score"] = min(p["score"], best_real - 0.25)
        return pool

    def build_worlds(self, nodes):
        worlds = []
        for sd in self.seeds:
            rng = random.Random(sd)
            sub = [n for n in nodes if rng.random() < self.frac]
            if len(sub) >= 6:
                worlds.append(self._make_pool(sub, sd))
        return worlds

    def _pick(self, policy, pool, probed, k):
        cand = [i for i in range(len(pool)) if i not in probed]
        if not cand: return []
        fam_count, fam_sum = {}, {}
        for i in probed:
            f = pool[i]["family"]; fam_count[f] = fam_count.get(f, 0) + 1; fam_sum[f] = fam_sum.get(f, 0) + pool[i]["score"]
        glob = (sum(fam_sum.values()) / max(1, len(probed))) if probed else 90.0
        prior = lambda i: (fam_sum[pool[i]["family"]] / fam_count[pool[i]["family"]]) if fam_count.get(pool[i]["family"]) else glob
        val = lambda i: pool[i].get("pred", prior(i)) + policy.beta * pool[i]["std"] + (0.05 if fam_count.get(pool[i]["family"], 0) == 0 else 0.0)
        if getattr(policy, "template", "") == "dsl":
            if len(probed) >= getattr(policy, "stop_after", 10**9): return []
            fams = sorted({pool[i]["family"] for i in cand}); w = getattr(policy, "weights", {}) or {}
            tot = sum(w.values()) or 1.0; n = max(1, len(probed))
            deficit = {f: (w.get(f, 1.0 / max(1, len(fams))) / tot) * n - fam_count.get(f, 0) for f in fams}
            rng = random.Random(getattr(policy, "seed", 0) + len(probed))
            fam = min(fams, key=lambda f: fam_count.get(f, 0)) if rng.random() < getattr(policy, "recovery", 0.0) else max(deficit, key=deficit.get)
            sub = [i for i in cand if pool[i]["family"] == fam] or cand
            return sorted(sub, key=lambda i: -val(i))[:k]
        if policy.template == "ucb":
            order = sorted(cand, key=lambda i: -val(i))
        elif policy.template == "lineage":
            order = sorted(cand, key=lambda i: (pool[i]["family"] != max({pool[j]["family"] for j in cand}, key=lambda f: (fam_sum.get(f, 0) / fam_count[f]) if fam_count.get(f) else -1e9), -val(i)))
        elif policy.template == "rotate":
            order = sorted(cand, key=lambda i: (fam_count.get(pool[i]["family"], 0), -val(i)))
        else:
            least = min({pool[i]["family"] for i in cand}, key=lambda f: fam_count.get(f, 0))
            e1 = max(cand, key=val); e2 = min([i for i in cand if pool[i]["family"] == least], key=lambda i: -pool[i]["std"]); e3 = max(cand, key=lambda i: pool[i]["std"])
            order = [e1] + [i for i in (e2, e3) if i != e1] + sorted(cand, key=lambda i: -val(i))
        return order[:k]

    def simulate(self, policy, pool, budget=12, k=3, W=3):
        probed, probes, eff = {}, 0, 0
        while probes < budget:
            picks = self._pick(policy, pool, probed, min(k, budget - probes))
            if not picks: break
            eff += math.ceil(len(picks) / W)
            for i in picks:
                probed[i] = pool[i]["score"]; probes += 1
        vals = sorted(probed.values(), reverse=True); topk = vals[:min(self.topk, len(vals))]
        target = max([p["score"] for p in pool if p["source"] == "realized"] or [max(vals or [100.0])])
        scale = max(1e-6, (max(p["score"] for p in pool) - min(p["score"] for p in pool)))
        regret = max(0.0, target - (max(vals) if vals else 0.0))
        reward = 1.0 - regret / scale - self.lam * (eff / max(1, probes)) - 0.02 * (budget - probes) / max(1, budget)
        return {"reward": round(reward, 6), "regret": round(regret, 4), "probes": probes,
                "parallel_penalty": round(eff / max(1, probes), 6)}

    def score(self, policy, worlds):
        return float(np.mean([self.simulate(policy, w)["reward"] for w in worlds])) if worlds else -1e9

class RRSI:
    """七条正则的本地实现（提案侧 A/B/C + 选择侧 D/E/F/G）。"""
    @staticmethod
    def annealed_budget(round_id, rounds_total, e0=3):
        return max(1, round(e0 * (1 - round_id / max(1, rounds_total))))

    @staticmethod
    def noise_floor(values, k=1.0):
        v = np.asarray(values, dtype=float); return float(v.mean() - k * v.std(ddof=0))

    @staticmethod
    def cost_rule(ds, dc, b0=0.0, b1=0.1):
        return dc <= b0 + b1 * abs(ds)

    @staticmethod
    def critic(recipe, forbidden=("label", "target_leak", "test_label", "future")):
        bad = [k for k in recipe if any(t in str(k).lower() for t in forbidden)]
        return {"ok": not bad, "issues": bad}

    @staticmethod
    def prune(family_stats, window=8, gap=1.5):
        if not family_stats: return []
        best = max(s.get("best", -1e9) for s in family_stats.values())
        return [f for f, s in family_stats.items()
                if s.get("n", 0) >= window and s.get("best", -1e9) < best - gap]

class DreamRSI:
    """在线探索 → 回放 → 做梦选策略 → 部署 的编排器。"""
    def __init__(self, executor, sampler, policies, out_dir=None, seed=0, sim=None):
        self.executor, self.sampler, self.policies = executor, sampler, list(policies)
        self.current = self.policies[0] if self.policies else None
        self.ledger = Ledger((Path(out_dir) / "ledger.jsonl") if out_dir else None)
        self.sim = sim or ReplaySimulator()
        self.seed = seed; self.out = Path(out_dir) if out_dir else None
        self.seen = set(); self.pruned = set()
        if self.out: self.out.mkdir(parents=True, exist_ok=True)

    def _fam(self, cfg):
        return cfg.get("family") or (cfg.get("iron") or {}).get("family") or "unknown"

    def _nodes(self):
        return [{"family": self._fam(n.cfg), "vec": space.to_vector(n.cfg), "score": n.metrics["score"], "order": n.created}
                for n in self.ledger.nodes if n.status == "accepted" and "score" in n.metrics]

    def online(self, n=8, candidate_pool=None):
        self.pruned = set(RRSI.prune(self.ledger.family_stats()))
        pool = candidate_pool or self.sampler(200)
        # 把候选池转成 replay 池（真实分数未知 → 交给 executor 现算）
        nodes = self._nodes()
        if len(nodes) >= 8:
            X = np.array([n["vec"] for n in nodes]); y = np.array([n["score"] for n in nodes])
            rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=self.seed).fit(X, y)
            world = []
            for i, c in enumerate(pool):
                v = np.array(space.to_vector(c))[None, :]
                pr = np.array([t.predict(v)[0] for t in rf.estimators_])
                world.append({"family": self._fam(c), "vec": space.to_vector(c), "score": 0.0,
                              "pred": float(pr.mean()), "std": float(pr.std()), "source": "candidate", "cfg": c, "order": i})
        else:
            world = [{"family": self._fam(c), "vec": space.to_vector(c), "score": 0.0, "pred": 90.0, "std": 1.0,
                      "source": "candidate", "cfg": c, "order": i} for i, c in enumerate(pool)]
        probed = {}
        for _ in range(n):
            picks = self.sim._pick(self.current, world, probed, 1)
            if not picks: break
            i = picks[0]; c = world[i]["cfg"]
            if self._fam(c) in self.pruned: probed[i] = -1; continue
            if space.key(c) in self.seen: probed[i] = -1; continue
            self.seen.add(space.key(c))
            chk = RRSI.critic(c)
            if not chk["ok"]:
                self.ledger.add(Node(node_id=space.key(c), cfg=c, status="rejected", reason="critic:" + ",".join(chk["issues"]))); continue
            try:
                met = self.executor.evaluate(c)
            except Exception as e:
                self.ledger.add(Node(node_id=space.key(c), cfg=c, status="rejected", reason=f"error:{type(e).__name__}")); continue
            cost = float(met.get("cost", 0.0))
            self.ledger.add(Node(node_id=space.key(c), cfg=c, status="accepted", metrics=met, cost=cost, wall=cost))
            probed[i] = met["score"]
        return len([n for n in self.ledger.nodes if n.status == "accepted"])

    def dream(self, round_id=0, rounds_total=4, m_revisions=24):
        nodes = self._nodes()
        if len(nodes) < 6: return None, -1e9
        worlds = self.sim.build_worlds(nodes)
        rng = random.Random(self.seed + round_id)
        max_edits = RRSI.annealed_budget(round_id, rounds_total, e0=3)
        cands = []
        for _ in range(m_revisions):
            base = rng.choice(self.policies)
            if getattr(base, "template", "") == "dsl":
                from .policy import DSLPolicy
                keys = list(base.weights)
                rng.shuffle(keys)
                edited = set(keys[:max_edits])
                w = {f: (max(0.05, v * rng.uniform(0.5, 1.8)) if f in edited else v) for f, v in base.weights.items()}
                cands.append(DSLPolicy(beta=base.beta * rng.uniform(0.8, 1.2), weights=w,
                                       stop_after=base.stop_after, recovery=base.recovery, seed=rng.randint(0, 9999)))
            else:
                from .policy import Policy
                cands.append(Policy(base.template, max(0.1, min(4.0, base.beta * rng.uniform(0.6, 1.6))), seed=rng.randint(0, 9999)))
        def _metrics(p):
            rs = [self.sim.simulate(p, w) for w in worlds]
            return float(np.mean([r["reward"] for r in rs])), float(np.mean([r["probes"] for r in rs]))
        base_r, base_p = _metrics(self.current) if self.current else (0.0, 1.0)
        scored = sorted([(*_metrics(p), p) for p in cands], key=lambda t: -t[0])
        # RRSI-E 噪声下限 + RRSI-F 成本规则
        best = scored[0][0]; delta = 0.01
        admissible = [(s, p) for s, pr, p in scored
                      if s >= best - delta and RRSI.cost_rule(s - base_r, (pr - base_p) / max(1.0, base_p))]
        self.current = admissible[0][1] if admissible else scored[0][2]
        if self.out:
            (self.out / f"dream_round{round_id}.json").write_text(json.dumps(
                {"best": best, "admissible": len(admissible), "policy": [getattr(self.current, "template", "dsl"), self.current.beta]},
                ensure_ascii=False, indent=1), encoding="utf-8")
        return self.current, best

    def run(self, rounds=4, probes_per_round=8):
        curve = []
        for r in range(rounds):
            before = self.ledger.frontier()["score"]
            self.online(probes_per_round)
            _, replay = self.dream(r, rounds)
            after = self.ledger.frontier()["score"]
            total_cost = round(sum(n.cost for n in self.ledger.nodes if n.status == "accepted"), 2)
            curve.append({"round": r, "best_before": before, "best_after": after,
                          "replay": round(replay, 4), "cells": len(self.ledger.nodes), "total_cost_s": total_cost,
                          "policy": [getattr(self.current, "template", "dsl"), round(self.current.beta, 3)],
                          "pruned": sorted(self.pruned)})
            print(json.dumps(curve[-1], ensure_ascii=False), flush=True)
        if self.out:
            (self.out / "efficiency_curve.json").write_text(json.dumps(curve, ensure_ascii=False, indent=1), encoding="utf-8")
        return curve
def _cli():
    import argparse
    from .competition_executor import CompetitionExecutor
    from .pipeline_executor import PipelineExecutor
    from .competition_adapter import CompetitionPipelineExecutor
    from .policy import Policy
    ap = argparse.ArgumentParser(description="DreamRSI+RRSI 框架 CLI（默认竞赛执行器）")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--probes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=891)
    ap.add_argument("--space", choices=["recipes","directions","evolution","pipeline","competition","self"], default="recipes")
    a = ap.parse_args()
    import random
    rng = random.Random(a.seed)
    fams = ["catboost", "rff_gp", "local_gp"]
    from .plugins import get_space
    sp = get_space(a.space); holder = {}
    def sampler(n):
        led = holder.get("sim").ledger if holder.get("sim") else None
        return sp.sample(n, rng, led)
    policies = [Policy(t, b) for t in ("ucb", "lineage", "rotate", "portfolio") for b in (0.2, 0.5, 1.0, 2.0)]
    if a.space == "pipeline": ex = PipelineExecutor(a.data_dir)
    elif a.space in ("competition", "self"): ex = CompetitionPipelineExecutor(a.data_dir)
    else: ex = CompetitionExecutor(a.data_dir)
    sim = DreamRSI(ex, sampler, policies, out_dir=a.out, seed=a.seed)
    holder["sim"] = sim
    sim.run(rounds=a.rounds, probes_per_round=a.probes)

if __name__ == "__main__":
    _cli()
