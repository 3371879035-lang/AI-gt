from pathlib import Path
p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\replay3.py")
t=p.read_text(encoding="utf-8")
start=t.index("    curve = np.array([max(0.0, c) for c in curve], dtype=float)")
end=t.index("def replay_worlds(")
new_tail='''    vals = sorted([v for v in probed.values()], reverse=True)
    topk = vals[:min(3, len(vals))]
    topk_mean = float(np.mean(topk)) if topk else 0.0
    scale = max(1e-6, (max(p["score"] for p in pool) - min(p["score"] for p in pool)))
    target = max([p["score"] for p in pool if p["source"] == "realized"] or [topk_mean])
    regret = max(0.0, target - (max(vals) if vals else 0.0))
    # 主奖励：找回的 top-3 平均质量（连续、对"探到哪些配方"敏感）；辅以 regret 与并行惩罚
    reward = 1.0 - regret / scale - 0.15 * (eff / max(1, probes)) - 0.02 * (budget - probes) / max(1, budget)
    return {"reward": round(reward, 6), "top3_mean": round(topk_mean, 4), "regret": round(regret, 4),
            "parallel_penalty": round(eff / max(1, probes), 6), "probes": probes}

'''
t=t[:start]+new_tail+t[end:]
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("replay3 奖励改为 top-3 找回质量（连续可分辨）")
