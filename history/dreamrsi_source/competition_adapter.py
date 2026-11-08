"""赛题适配：铁次模型 + 时长双模型融合 + 训练侧水平校准，完整竞赛管线。"""
from __future__ import annotations
import random, time
import numpy as np
from sklearn.model_selection import KFold
import data, features, zoo
from dreamrsi import space

FAMS = ["catboost", "rff_gp", "local_gp"]
OPTS = {"loss": ["MAE", "RMSE"], "depth": [3, 5], "iterations": [300, 700],
        "lr": [0.02, 0.035, 0.05], "l2": [3, 10, 30]}

def _cfg(rng):
    return {"family": rng.choice(FAMS), "loss": rng.choice(OPTS["loss"]), "depth": rng.choice(OPTS["depth"]),
            "iterations": rng.choice(OPTS["iterations"]), "lr": rng.choice(OPTS["lr"]), "l2": rng.choice(OPTS["l2"])}

class CompetitionSpace:
    name = "competition"
    def sample(self, n, rng, ledger=None):
        return [{"iron": _cfg(rng), "time_a": _cfg(rng), "time_b": _cfg(rng),
                 "w": rng.choice([0.0, 0.3, 0.5, 0.7, 1.0]),
                 "calibration": rng.choice(["none", "level"]),
                 "ratios": rng.choice([0, 1])} for _ in range(n)]

class CompetitionPipelineExecutor:
    def __init__(self, data_dir, folds=3, seed=20261007):
        dd = data.load_all(data_dir)
        self.raw = dd; self.folds = folds; self.seed = seed; self.cache = {}
    def _wmape(self, a, b): return float(np.abs(a-b).sum()/a.sum())
    def _model(self, c):
        if c["family"] == "catboost":
            return zoo.make_model({"name":"catboost","loss":c["loss"],"depth":c["depth"],
                                   "iterations":min(c["iterations"],300),"lr":c["lr"],"l2":c["l2"],"bags":1})
        if c["family"] == "rff_gp":
            return zoo.make_model({"name":"rff_gp","n_components":256,"gamma":0.05,"alpha":1.0})
        return zoo.make_model({"name":"local_gp","n_neighbors":max(5,int(c["depth"]*10))})
    def evaluate(self, cfg):
        k = space.key(cfg)
        if k in self.cache: return self.cache[k]
        t0 = time.time()
        try:
            dd = self.raw
            X, names, _ = features.build_features(dd["Xtr"], dd["feature_names"], use_ratios=bool(cfg["ratios"]))
            y = dd["ytr"]; irons, times = [], []
            for tr, va in KFold(n_splits=self.folds, shuffle=True, random_state=self.seed).split(X):
                mi = self._model(cfg["iron"]); mi.fit(X[tr], y[tr][:, [0]])
                pi = mi.predict(X[va])[:, 0]
                ma = self._model(cfg["time_a"]); mb = self._model(cfg["time_b"])
                ma.fit(X[tr], y[tr][:, [1]]); mb.fit(X[tr], y[tr][:, [1]])
                pa = ma.predict(X[va])[:, 0]; pb = mb.predict(X[va])[:, 0]
                pt = cfg["w"]*pa + (1-cfg["w"])*pb
                if cfg["calibration"] == "level":
                    # 仅用训练折估计水平偏移（不使用测试信息）
                    ta = ma.predict(X[tr])[:, 0]; tb = mb.predict(X[tr])[:, 0]
                    pt_tr = cfg["w"]*ta + (1-cfg["w"])*tb
                    pt = pt + (y[tr, 1].mean() - pt_tr.mean())
                irons.append(self._wmape(y[va,0], pi)); times.append(self._wmape(y[va,1], pt))
            iron = float(np.mean(irons)); tm = float(np.mean(times))
            out = {"iron": round(iron,6), "time": round(tm,6),
                   "score": float(100*(1-0.5*iron-0.5*tm)), "cost": round(time.time()-t0, 3)}
        except Exception:
            out = {"iron":1.0,"time":1.0,"score":0.0,"cost":round(time.time()-t0,3)}
        self.cache[k] = out
        return out