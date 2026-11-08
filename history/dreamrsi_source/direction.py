"""方向探索器：DreamRSI 的精髓用于"探索方向"，而不是单点分数。"""
from __future__ import annotations
import json, random, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import data, features, zoo
from . import space

FAMS = ["catboost", "rff_gp", "local_gp"]
TRANSFORMS = ["raw", "log"]
RATIOS = [0, 1]

def directions():
    return [(f, t, r) for f in FAMS for t in TRANSFORMS for r in RATIOS]

def dir_key(d): return "|".join(map(str, d))

class DirectionMap:
    def __init__(self):
        self.map = {dir_key(d): {"dir": d, "n": 0, "best": -1e9, "best_iron": -1e9, "best_time": -1e9,
                                  "recipes": []} for d in directions()}
        self.evals = 0; self.frontier = -1e9; self.stall = 0; self.escapes = 0
    def add(self, d, cfg, iron, tm, score):
        e = self.map[dir_key(d)]
        is_new = e["n"] == 0
        e["n"] += 1; e["best"] = max(e["best"], score)
        e["best_iron"] = max(e["best_iron"], -iron); e["best_time"] = max(e["best_time"], -tm)
        e["recipes"].append({"cfg": cfg, "iron": iron, "time": tm, "score": score})
        self.evals += 1
        if score > self.frontier + 1e-9: self.frontier = score; self.stall = 0
        else: self.stall += 1
        return is_new
    def coverage(self): return sum(1 for e in self.map.values() if e["n"] > 0) / len(self.map)
    def recommend(self, k=3):
        rows = sorted(self.map.values(), key=lambda e: (e["n"], e["best"] * -1))
        return [e["dir"] for e in rows[:k]]
    def specialist(self, target):
        key = "best_iron" if target == "iron" else "best_time"
        best = max(self.map.values(), key=lambda e: e[key])
        if best[key] <= -1e9: return None
        rec = min(best["recipes"], key=lambda r: r[target])
        return {"dir": best["dir"], **rec}
    def to_json(self):
        return {"evals": self.evals, "coverage": round(self.coverage(), 3), "frontier": self.frontier,
                "stall": self.stall, "escapes": self.escapes,
                "directions": {k: {kk: vv for kk, vv in v.items() if kk != "recipes"} for k, v in self.map.items()},
                "specialist_iron": self.specialist("iron"), "specialist_time": self.specialist("time")}

def make_recipe(d, rng):
    fam, tr, ratio = d
    cfg = {**space.sample(rng), "family": fam, "target_transform": tr, "ratios": ratio}
    return cfg

class Evaluator:
    def __init__(self, data_dir, seed=20261007):
        dd = data.load_all(data_dir)
        X, names, _ = features.build_features(dd["Xtr"], dd["feature_names"], use_ratios=True)
        self.X, self.names, self.y = X, names, dd["ytr"]
        rng = np.random.RandomState(seed); idx = rng.permutation(len(X)); cut = int(len(X)*0.75)
        self.tr, self.va = idx[:cut], idx[cut:]; self.cache = {}
    def wmape(self, a, b): return float(np.abs(a-b).sum()/a.sum())
    def score(self, cfg):
        key = space.key(cfg)
        if key in self.cache: return self.cache[key]
        fam = cfg["family"]
        if fam == "catboost":
            m = zoo.make_model({"name":"catboost","loss":cfg["loss"],"depth":cfg["depth"],
                                "iterations":min(cfg["iterations"],250),"lr":cfg["lr"],"l2":cfg["l2"],"bags":1})
        elif fam == "rff_gp":
            m = zoo.make_model({"name":"rff_gp","n_components":256,"gamma":0.05,"alpha":1.0})
        else:
            m = zoo.make_model({"name":"local_gp","n_neighbors":max(5,int(cfg["depth"]*10))})
        try:
            m.fit(self.X[self.tr], self.y[self.tr]); p = m.predict(self.X[self.va])
            iron = self.wmape(self.y[self.va,0], p[:,0]); tm = self.wmape(self.y[self.va,1], p[:,1])
            s = 100*(1-0.5*iron-0.5*tm)
        except Exception:
            iron = tm = 1.0; s = 0.0
        self.cache[key] = (float(iron), float(tm), float(s))
        return self.cache[key]

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--evals", type=int, default=60)
    ap.add_argument("--out", default="runs/direction")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(a.data_dir); dm = DirectionMap(); rng = random.Random(891)
    seen = set()
    for step in range(a.evals):
        recs = dm.recommend(k=3)
        d = recs[step % len(recs)]
        cfg = make_recipe(d, rng); key = space.key(cfg)
        if key in seen: continue
        seen.add(key)
        iron, tm, s = ev.score(cfg)
        new = dm.add(d, cfg, iron, tm, s)
        if new and dm.stall > 0: dm.escapes += 1
        if (step+1) % 15 == 0:
            print(json.dumps({"step": step+1, "coverage": round(dm.coverage(),3), "frontier": round(dm.frontier,3),
                              "stall": dm.stall, "escapes": dm.escapes}, ensure_ascii=False), flush=True)
    report = dm.to_json()
    report["recommend_next"] = [list(map(str, d)) for d in dm.recommend(k=5)]
    (out / "direction_map.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"coverage": report["coverage"], "evals": report["evals"],
                      "frontier": report["frontier"], "escapes": report["escapes"],
                      "recommend_next": report["recommend_next"]}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()