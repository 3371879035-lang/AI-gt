"""Dream worlds：用重采样/分组切分构造多个"世界"，要求候选跨世界一致后再晋级。"""
from __future__ import annotations
import numpy as np

def build_worlds(X, y, groups=None, seed=891, n_boot=2, holdout=0.2):
    rng = np.random.RandomState(seed)
    n = len(X); idx = np.arange(n); rng.shuffle(idx)
    cut = int(n * (1 - holdout)); tr, va = idx[:cut], idx[cut:]
    worlds = {"full_holdout": (tr, va)}
    for b in range(n_boot):
        trb = rng.choice(n, int(n * 0.8), replace=True)
        worlds[f"boot{b}"] = (trb, va)
    if groups is not None:
        g = np.asarray(groups)
        for val in np.unique(g):
            va_g = np.where(g == val)[0]
            tr_g = np.where(g != val)[0]
            if len(va_g) >= 20 and len(tr_g) >= 50:
                worlds[f"group_{val}"] = (tr_g, va_g)
    return worlds

def wmape(y, p): return float(np.abs(y - p).sum() / y.sum())

def score_of(iron, tm): return float(100 * (1 - 0.5 * iron - 0.5 * tm))

def eval_worlds(cfg, D, worlds, model_from_cfg):
    """返回逐世界指标与跨世界一致性（score 的均值/标准差/最差）。"""
    out = {}
    for name, (tr, va) in worlds.items():
        m = model_from_cfg(cfg)
        if cfg["family"].startswith("learners"): m.feature_names = D["names"]
        m.fit(D["Xtr"][tr], D["ytr"][tr])
        P = m.predict(D["Xtr"][va])
        iron = wmape(D["ytr"][va, 0], P[:, 0]); tm = wmape(D["ytr"][va, 1], P[:, 1])
        out[name] = {"iron": round(iron, 6), "time": round(tm, 6), "score": round(score_of(iron, tm), 4)}
    scores = np.array([v["score"] for v in out.values()])
    return {"worlds": out, "mean": round(float(scores.mean()), 4),
            "std": round(float(scores.std()), 4), "worst": round(float(scores.min()), 4),
            "consistency": round(float((scores > 0).mean()), 3)}