"""完整竞赛管线执行器：铁次模型 + 时长模型 分别训练，合并评分。"""
from __future__ import annotations
import numpy as np
import data, features, zoo
from dreamrsi import space

class PipelineExecutor:
    def __init__(self, data_dir, seed=20261007, holdout=0.25, folds=3):
        dd = data.load_all(data_dir)
        X, names, _ = features.build_features(dd["Xtr"], dd["feature_names"], use_ratios=True)
        self.X, self.y = X, dd["ytr"]
        rng = np.random.RandomState(seed); idx = rng.permutation(len(X)); cut = int(len(X)*(1-holdout))
        self.tr, self.va = idx[:cut], idx[cut:]
        self.cache = {}; self.folds = folds
    def _wmape(self, a, b): return float(np.abs(a-b).sum()/a.sum())
    def _model(self, cfg):
        fam = cfg["family"]
        if fam == "catboost":
            return zoo.make_model({"name":"catboost","loss":cfg.get("loss","MAE"),"depth":cfg.get("depth",3),
                                   "iterations":min(cfg.get("iterations",300),300),"lr":cfg.get("lr",0.035),
                                   "l2":cfg.get("l2",10),"bags":1})
        if fam == "rff_gp":
            return zoo.make_model({"name":"rff_gp","n_components":256,"gamma":0.05,"alpha":1.0})
        return zoo.make_model({"name":"local_gp","n_neighbors":max(5,int(cfg.get("depth",3)*10))})
    def evaluate(self, cfg):
        k = space.key(cfg)
        if k in self.cache: return self.cache[k]
        try:
            iron_cfg = dict(cfg)
            time_cfg = dict(cfg); time_cfg["family"] = cfg.get("time_family", cfg["family"])
            import time as _t
            from sklearn.model_selection import KFold
            t0=_t.time(); irons=[]; tms=[]
            for tr, va in KFold(n_splits=self.folds, shuffle=True, random_state=20261007).split(self.X):
                mi = self._model(iron_cfg); mt = self._model(time_cfg)
                mi.fit(self.X[tr], self.y[tr][:, [0]]); mt.fit(self.X[tr], self.y[tr][:, [1]])
                irons.append(self._wmape(self.y[va,0], mi.predict(self.X[va])[:, 0]))
                tms.append(self._wmape(self.y[va,1], mt.predict(self.X[va])[:, 0]))
            iron=float(np.mean(irons)); tm=float(np.mean(tms))
            cost=_t.time()-t0
            out = {"iron": round(float(iron),6), "time": round(float(tm),6),
                   "score": float(100*(1-0.5*iron-0.5*tm)), "cost": round(float(cost),3)}
        except Exception:
            out = {"iron": 1.0, "time": 1.0, "score": 0.0}
        self.cache[k] = out
        return out