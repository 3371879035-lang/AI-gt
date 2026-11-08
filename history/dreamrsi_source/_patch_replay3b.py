from pathlib import Path
p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\replay3.py")
t=p.read_text(encoding="utf-8")
# 1) 池子：dream 候选封顶在 best-realized 之下，保证靶心唯一
old1='''                pool.append({"family": fam, "vec": space.to_vector(cfg), "score": float(pr.mean()),
                             "std": float(pr.std()), "source": "dream", "cfg": cfg})
    return pool'''
new1='''                pool.append({"family": fam, "vec": space.to_vector(cfg), "score": float(pr.mean()),
                             "std": float(pr.std()), "source": "dream", "cfg": cfg})
    best_real = max([p["score"] for p in pool if p["source"] == "realized"] or [100.0])
    for p in pool:
        if p["source"] == "dream":
            p["score"] = min(p["score"], best_real - 0.25)   # 靶心唯一：只有真实最优能打满
    return pool'''
assert old1 in t; t=t.replace(old1,new1)
# 2) 奖励：probes-to-best + regret + auc 次级 tie-break
old2='''    curve = np.array([max(0.0, c) for c in curve], dtype=float)
    auc = float(np.mean(curve / max(1e-9, max_possible))) if len(curve) else 0.0
    thr = 0.98 * max_possible
    hit = np.where(curve >= thr)[0]
    p2t = int(hit[0]) + 1 if len(hit) else budget + 1
    # 走到好配方越早越好：probes-to-threshold 为主，auc 为辅
    reward = -p2t / max(1, budget) + 0.1 * auc - lam * (eff / max(1, probes))
    return {"reward": round(reward, 6), "auc": round(auc, 6), "probes_to_threshold": p2t,
            "parallel_penalty": round(eff / max(1, probes), 6), "probes": probes}'''
new2='''    curve = np.array([max(0.0, c) for c in curve], dtype=float)
    auc = float(np.mean(curve / max(1e-9, max_possible))) if len(curve) else 0.0
    target = max([p["score"] for p in pool if p["source"] == "realized"] or [max_possible])
    hit = np.where(curve >= target - 1e-9)[0]
    probes_to_best = int(hit[0]) + 1 if len(hit) else budget + 1
    final_best = float(curve.max()) if len(curve) else 0.0
    regret = max(0.0, target - final_best)
    scale = max(1e-6, target - min([p["score"] for p in pool] or [target - 1]))
    reward = (-probes_to_best / max(1, budget) - 0.5 * regret / scale
              - lam * (eff / max(1, probes)) + 1e-6 * auc)
    return {"reward": round(reward, 6), "auc": round(auc, 6), "probes_to_best": probes_to_best,
            "regret": round(regret, 4), "parallel_penalty": round(eff / max(1, probes), 6),
            "probes": probes}'''
assert old2 in t; t=t.replace(old2,new2)
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("replay3 已改为 best-realized 靶心 + regret + 唯一靶")
