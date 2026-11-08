"""自探索 v2：扩展 grammar + 条件提议器（组件按序生成，条件于前序组件）。"""
from __future__ import annotations
import random, math
import numpy as np

COMPONENTS = {
    "feature_block": ["base", "ratios"],
    "iron_model": ["catboost", "rff_gp", "local_gp"],
    "iron_obj": ["MAE", "RMSE"],
    "depth": [3, 5],
    "bags": [1, 10],
    "lr": [0.02, 0.035, 0.05],
    "l2": [3, 10, 30],
    "iterations": [300, 700],
    "time_model": ["catboost", "rff_gp", "local_gp"],
    "time_obj": ["MAE", "RMSE"],
    "target_transform": ["raw", "log"],
    "blend_w": [0.0, 0.3, 0.5, 0.7, 1.0],
    "calibration": ["none", "level"],
}
ORDER = list(COMPONENTS)
DEPS = {"iron_obj": "iron_model", "depth": "iron_model", "time_obj": "time_model", "bags": "iron_model",
        "lr": "iron_model", "l2": "iron_model", "iterations": "iron_model"}

def sample_program(rng):
    return {k: rng.choice(v) for k, v in COMPONENTS.items()}

def program_to_recipe(p):
    def m(fam, obj, depth, bags, lr=None, l2=None, iters=None):
        return {"family": fam, "loss": obj, "depth": depth, "iterations": iters or 300,
                "lr": lr or 0.035, "l2": l2 or 10, "bags": bags,
                "target_transform": p["target_transform"]}
    return {"iron": m(p["iron_model"], p["iron_obj"], p["depth"], p["bags"], p["lr"], p["l2"], p["iterations"]),
            "time_a": m(p["time_model"], p["time_obj"], 3, 1, 0.035, 10, 300),
            "time_b": m(p["time_model"], p["time_obj"], 3, 1, 0.035, 10, 300),
            "w": p["blend_w"], "calibration": p["calibration"],
            "ratios": 1 if p["feature_block"] != "base" else 0}

class Proposer:
    def __init__(self, temperature=2.0, explore=0.25):
        self.temp, self.explore = temperature, explore
        # RRSI-G 先验：已知弱组件初始降权
        self.prior = {("iron_model","local_gp"):0.5, ("time_model","local_gp"):0.5,
                      ("target_transform","log"):0.5}
        self.banned = set()
        self.marg = {k: {v: [] for v in vals} for k, vals in COMPONENTS.items()}
        self.cond = {}
    def update(self, ledger):
        for n in getattr(ledger, "nodes", []):
            if n.status != "accepted" or "score" not in n.metrics: continue
            p = self._to_program(n.cfg)
            if not p: continue
            for k, v in p.items(): self.marg[k][v].append(n.metrics["score"])
            for child, parent in DEPS.items():
                key = (parent, p[parent])
                self.cond.setdefault(key, {}).setdefault(child, {}).setdefault(p[child], []).append(n.metrics["score"])
    @staticmethod
    def _to_program(cfg):
        if "iron" not in cfg: return None
        return {"feature_block": "ratios" if cfg.get("ratios") else "base",
                "iron_model": cfg["iron"]["family"], "iron_obj": cfg["iron"].get("loss","MAE"),
                "depth": cfg["iron"].get("depth",3), "bags": cfg["iron"].get("bags",1),
                "time_model": cfg["time_a"]["family"], "time_obj": cfg["time_a"].get("loss","MAE"),
                "target_transform": cfg["iron"].get("target_transform","raw"),
                "blend_w": cfg.get("w",0.5), "calibration": cfg.get("calibration","none"),
                "lr": cfg["iron"].get("lr",0.035), "l2": cfg["iron"].get("l2",10), "iterations": cfg["iron"].get("iterations",300)}
    def _w(self, arrs, key=None):
        means = [float(np.mean(a)) if len(a) >= 3 else None for a in arrs]
        best = max([m for m in means if m is not None], default=None)
        if key and best is not None:
            for v, m in zip(COMPONENTS[key], means):
                if m is not None and m < best - 1.5:
                    self.banned.add((key, v))  # 轮内自适应淘汰
        w = []
        for v, a, m in zip(COMPONENTS[key] if key else [None]*len(arrs), arrs, means):
            base = math.exp((np.mean(a)-90.0)/self.temp)+0.1 if len(a) >= 2 else 1.0
            if m is not None and best is not None and m < best - 1.0:
                base *= 0.05  # RRSI-G 组件剪枝：明显落后则大幅降权
            if key and (key, v) in self.prior:
                base *= self.prior[(key, v)]
            if key and (key, v) in self.banned:
                base *= 0.01
            w.append(base)
        s = sum(w); return [x/s for x in w]
    def propose(self, n, rng, ledger=None):
        if ledger is not None: self.update(ledger)
        out = []
        for _ in range(n):
            if rng.random() < self.explore:
                out.append(sample_program(rng)); continue
            p = {}
            for k in ORDER:
                parent = DEPS.get(k)
                if parent and (parent, p.get(parent)) in self.cond and k in self.cond[(parent, p[parent])]:
                    table = self.cond[(parent, p[parent])][k]
                    vals = COMPONENTS[k]; arrs = [table.get(v, []) for v in vals]
                else:
                    vals = COMPONENTS[k]; arrs = [self.marg[k][v] for v in vals]
                p[k] = rng.choices(vals, weights=self._w(arrs, k))[0]
            out.append(p)
        return out

class SelfSpace:
    name = "self"
    def sample(self, n, rng, ledger=None):
        return [program_to_recipe(p) for p in Proposer().propose(n, rng, ledger)]