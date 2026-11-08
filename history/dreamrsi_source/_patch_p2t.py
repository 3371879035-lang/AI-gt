from pathlib import Path
p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\replay3.py")
t=p.read_text(encoding="utf-8")
old='''    curve = np.array([max(0.0, c) for c in curve], dtype=float)
    auc = float(np.mean(curve / max(1e-9, max_possible))) if len(curve) else 0.0
    return {"reward": round(auc - lam * (eff / max(1, probes)), 6), "auc": round(auc, 6),
            "parallel_penalty": round(eff / max(1, probes), 6), "probes": probes}'''
new='''    curve = np.array([max(0.0, c) for c in curve], dtype=float)
    auc = float(np.mean(curve / max(1e-9, max_possible))) if len(curve) else 0.0
    thr = 0.98 * max_possible
    hit = np.where(curve >= thr)[0]
    p2t = int(hit[0]) + 1 if len(hit) else budget + 1
    # 走到好配方越早越好：probes-to-threshold 为主，auc 为辅
    reward = -p2t / max(1, budget) + 0.1 * auc - lam * (eff / max(1, probes))
    return {"reward": round(reward, 6), "auc": round(auc, 6), "probes_to_threshold": p2t,
            "parallel_penalty": round(eff / max(1, probes), 6), "probes": probes}'''
assert old in t
p.write_text(t.replace(old,new),encoding="utf-8")
import ast; ast.parse(p.read_text(encoding="utf-8")); print("replay3 奖励改为 probes-to-threshold 主导")
