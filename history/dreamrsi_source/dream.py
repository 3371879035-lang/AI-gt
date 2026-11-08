"""Dreaming：批量生成/评估策略变体，RRSI 正则后选出下一轮上线策略。"""
from __future__ import annotations
import hashlib, json, random
import numpy as np
from . import policy, replay2 as replay

class Dreamer:
    def __init__(self, seed=891, rounds_total=6, m_revisions=24, lam=0.5, w=3):
        self.seed, self.rounds_total, self.m_revisions, self.lam, self.w = seed, rounds_total, m_revisions, lam, w
        self.seen = set()
        self.history = []          # [(round, policy_key, V)]

    def _hash(self, p, round_id, edits):
        return hashlib.sha1(json.dumps([p.template, round(p.beta, 4), round_id, edits]).encode()).hexdigest()[:12]

    def propose(self, current, round_id, stalled=False):
        """RRSI-A 退火编辑预算 + 历史条件化 + 停滞重定向。"""
        rng = random.Random(self.seed + round_id)
        max_edits = max(1, round(3 * (1 - round_id / max(1, self.rounds_total))))
        out = []
        for _ in range(self.m_revisions):
            p = policy.Policy(current.template, current.beta, seed=self.seed + round_id)
            edits = 0
            if stalled:
                p.template = rng.choice([t for t in policy.TEMPLATES if t != current.template]); edits += 1
            while edits < max_edits:
                if rng.random() < 0.5:
                    p.template = rng.choice(policy.TEMPLATES)
                else:
                    p.beta = float(max(0.05, min(5.0, p.beta * (1 + rng.uniform(-0.6, 0.6)) if rng.random() < 0.5 else p.beta + rng.uniform(-0.5, 0.5))))
                edits += 1
            h = self._hash(p, round_id, edits)
            if h in self.seen: continue
            self.seen.add(h); out.append(p)
        return out

    def evaluate(self, policies, ledger_nodes, seeds, delta=0.01):
        """在 t 个 replay world 上算 V_m；RRSI-E 噪声下限 + RRSI-F 成本规则。"""
        worlds = replay.replay_worlds(ledger_nodes, seeds=seeds)  # 代理增强回放
        if not worlds: return None, []
        rows = []
        for p in policies:
            vals = []
            for grid, branches in worlds:
                vals.append(replay.simulate(p, grid, branches, budget=12, k=3, lam=self.lam)["reward"])
            v = sum(vals) / len(vals)
            rows.append((v, p))
        rows.sort(key=lambda t: -t[0])
        best_v = rows[0][0] if rows else 0.0
        self.last_spread = float(np.std([v for v, _ in rows])) if rows else 0.0
        # 噪声下限：只保留与最优差距在 δ 内的候选；再按复杂度（beta 偏离 1 的程度）轻微惩罚
        admissible = [(v - 0.01 * abs(p.beta - 1.0), p) for v, p in rows if v >= best_v - delta]
        admissible.sort(key=lambda t: -t[0])
        self.history.append((len(self.history), admissible[0][1].key(), admissible[0][0]) if admissible else None)
        return (admissible[0][1] if admissible else None), rows