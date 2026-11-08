"""搜索空间：模型配方（recipe）的采样、哈希与数值化。"""
from __future__ import annotations
import hashlib, json, random

SPACE = {
    "family": ["catboost", "learners:feature_attention", "learners:resmlp", "rff_gp", "local_gp"],
    "loss": ["MAE", "RMSE"],
    "depth": [3, 5],
    "iterations": [400, 700, 1000],
    "lr": [0.02, 0.035, 0.05],
    "l2": [3, 10, 30],
    "bags": [1, 10],
    "ratios": [0, 1],
    "window": [7, 14, 28],          # 仅序列特征可用时生效
    "target_transform": ["raw", "log"],
}

def sample(rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in SPACE.items()}

def key(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]

def to_vector(cfg: dict) -> list[float]:
    vec = []
    fam = cfg.get("family") or (cfg.get("iron") or {}).get("family")
    for k, values in SPACE.items():
        if k == "family":
            vec += [1.0 if fam == v else 0.0 for v in values]
        else:
            v = cfg.get(k, values[0])
            try:
                idx = values.index(v)
                vec.append(idx / max(1, len(values) - 1))
            except ValueError:
                vec.append(0.0)
    return vec

def neighbors(cfg: dict, rng: random.Random, n: int = 4) -> list[dict]:
    """局部变异：只改 1-2 个维度，用于 exploitation。"""
    out = []
    for _ in range(n):
        c = dict(cfg)
        for k in rng.sample(list(SPACE), k=rng.choice([1, 1, 2])):
            c[k] = rng.choice(SPACE[k])
        out.append(c)
    return out