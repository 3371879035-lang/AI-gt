"""Dream-RSI 策略模板：每个策略是可执行的选点规则，带一个 beta 旋钮。"""
from __future__ import annotations
import hashlib, json, math, random

TEMPLATES = ("ucb", "lineage", "rotate", "portfolio")

def _branch_stats(observed):
    """observed: {(branch, attempt): score} -> {branch: [scores]}"""
    st = {}
    for (b, a), s in observed.items():
        st.setdefault(b, []).append(s)
    return {b: sorted(v) for b, v in st.items()}

class Policy:
    def __init__(self, template="portfolio", beta=1.0, seed=0):
        self.template, self.beta, self.seed = template, float(beta), seed

    def key(self):
        return hashlib.sha1(json.dumps([self.template, round(self.beta, 4)], sort_keys=True).encode()).hexdigest()[:12]

    def select(self, observed, branches, depth, k):
        """返回 k 个动作：('refine', branch) 或 ('root', branch)。"""
        rng = random.Random(self.seed + int(self.beta * 1000))
        st = _branch_stats(observed)
        if self.template == "ucb":
            scored = []
            for b in branches:
                v = st.get(b, [])
                mean = sum(v) / len(v) if v else 0.0
                std = (sum((x - mean) ** 2 for x in v) / len(v)) ** 0.5 if len(v) > 1 else 0.0
                scored.append((mean + self.beta * std + 1e-6 * rng.random(), b))
            scored.sort(reverse=True)
            return [("refine" if depth.get(b, 0) > 0 else "root", b) for _, b in scored[:k]]
        if self.template == "lineage":
            scored = []
            for b in branches:
                v = st.get(b, [])
                trend = (v[-1] - v[0]) if len(v) > 1 else 0.0
                scored.append((trend + self.beta * depth.get(b, 0) + 1e-6 * rng.random(), b))
            scored.sort(reverse=True)
            return [("refine", b) for _, b in scored[:k]]
        if self.template == "rotate":
            order = sorted(branches, key=lambda b: (depth.get(b, 0) + self.beta * rng.random(), b))
            return [("refine" if depth.get(b, 0) > 0 else "root", b) for b in order[:k]]
        # portfolio: 1 exploit + 1 explore + 1 deepen
        best = max(branches, key=lambda b: (sum(st.get(b, [0])) / max(1, len(st.get(b, []))) + self.beta * rng.random()))
        least = min(branches, key=lambda b: depth.get(b, 0) + self.beta * rng.random())
        deepest = max(branches, key=lambda b: depth.get(b, 0) + self.beta * rng.random())
        acts = [("refine" if depth.get(best, 0) > 0 else "root", best),
                ("refine" if depth.get(least, 0) > 0 else "root", least),
                ("refine", deepest)]
        out = []
        for a in acts:
            if a not in out: out.append(a)
        return out[:k]

class DSLPolicy:
    """策略 DSL：每家族配额 + 批量 + 停止规则 + 回退概率 + 温度。"""
    def __init__(self, beta=1.0, weights=None, stop_after=12, recovery=0.1, seed=0):
        self.template = "dsl"
        self.beta = float(beta)
        self.weights = dict(weights or {})
        self.stop_after = int(stop_after)
        self.recovery = float(recovery)
        self.seed = seed

    def key(self):
        return hashlib.sha1(json.dumps(["dsl", round(self.beta, 4), sorted(self.weights.items()),
                                        self.stop_after, round(self.recovery, 3)], sort_keys=True).encode()).hexdigest()[:12]
