from pathlib import Path
# 1) policy.py 增加 DSLPolicy
p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\policy.py")
t=p.read_text(encoding="utf-8")
t += '''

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
'''
p.write_text(t,encoding="utf-8")

# 2) replay3._pick 支持 DSL
q=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\replay3.py")
s=q.read_text(encoding="utf-8")
anchor='''    if policy.template == "ucb":'''
dsl_branch='''    if getattr(policy, "template", "") == "dsl":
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
    if policy.template == "ucb":'''
assert anchor in s
s=s.replace(anchor, dsl_branch, 1)
q.write_text(s,encoding="utf-8")
import ast; ast.parse(s); print("DSLPolicy + replay3 DSL 支持已加入")
