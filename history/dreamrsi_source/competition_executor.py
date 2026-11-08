"""默认竞赛执行器：配方 -> 真实留出集评分（供 DreamRSI 框架直接调用）。"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import data, features, zoo
from dreamrsi import space

class CompetitionExecutor:
    def __init__(self, data_dir, seed=20261007, holdout=0.25):
        dd = data.load_all(data_dir)
        X, names, _ = features.build_features(dd["Xtr"], dd["feature_names"], use_ratios=True)
        self.X, self.y = X, dd["ytr"]
        rng = np.random.RandomState(seed); idx = rng.permutation(len(X)); cut = int(len(X)*(1-holdout))
        self.tr, self.va = idx[:cut], idx[cut:]
        self.cache = {}
    def _wmape(self, a, b): return float(np.abs(a-b).sum()/a.sum())
    def evaluate(self, cfg):
        k = space.key(cfg)
        if k in self.cache: return self.cache[k]
        fam = cfg["family"]
        if fam == "catboost":
            m = zoo.make_model({"name":"catboost","loss":cfg["loss"],"depth":cfg["depth"],
                                "iterations":min(cfg["iterations"],300),"lr":cfg["lr"],"l2":cfg["l2"],"bags":1})
        elif fam == "rff_gp":
            m = zoo.make_model({"name":"rff_gp","n_components":256,"gamma":0.05,"alpha":1.0})
        else:
            m = zoo.make_model({"name":"local_gp","n_neighbors":max(5,int(cfg["depth"]*10))})
        try:
            m.fit(self.X[self.tr], self.y[self.tr]); p = m.predict(self.X[self.va])
            iron = self._wmape(self.y[self.va,0], p[:,0]); tm = self._wmape(self.y[self.va,1], p[:,1])
            out = {"iron": round(iron,6), "time": round(tm,6), "score": float(100*(1-0.5*iron-0.5*tm))}
        except Exception:
            out = {"iron": 1.0, "time": 1.0, "score": 0.0}
        self.cache[k] = out
        return out