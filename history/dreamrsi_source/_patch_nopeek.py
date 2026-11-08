from pathlib import Path
p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\replay3.py")
t=p.read_text(encoding="utf-8")
start=t.index("def _pick(")
end=t.index("def simulate(")
new_pick='''def _pick(policy, pool, probed, k):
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

'''
t=t[:start]+new_pick+t[end:]
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("replay3._pick 已改为只看已揭示信息（不偷看未揭示分数）")
