"""Evo-Dream-RSI：全本地进化策略搜索（无 LLM、无联网），以真实 CV 为适应度。"""
from __future__ import annotations
import argparse, json, random, sys, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import data, features, zoo
from . import space

FAMS = ["catboost", "rff_gp", "local_gp"]  # 演示用快速家族；learners 家族可在预算充足时加入

@dataclass
class Genome:
    weights: dict
    beta: float
    batch: int
    refine_ratio: float
    recovery: float
    def key(self): return json.dumps([sorted(self.weights.items()), round(self.beta,3), self.batch, round(self.refine_ratio,2), round(self.recovery,2)])

def random_genome(rng):
    return Genome({f: rng.uniform(0.2, 2.0) for f in FAMS}, rng.choice([0.2,0.5,1.0,2.0]),
                  rng.choice([1,2,3]), rng.uniform(0.2,0.9), rng.choice([0.0,0.1,0.3]))

def mutate(g, rng, edits=2):
    w = dict(g.weights); b, k, rr, rec = g.beta, g.batch, g.refine_ratio, g.recovery
    for _ in range(edits):
        op = rng.random()
        if op < 0.5: f = rng.choice(FAMS); w[f] = max(0.05, w[f] * rng.uniform(0.5, 1.8))
        elif op < 0.7: b = float(max(0.1, min(4.0, b + rng.uniform(-0.5, 0.5))))
        elif op < 0.85: k = rng.choice([1,2,3])
        elif op < 0.95: rr = float(np.clip(rr + rng.uniform(-0.2, 0.2), 0.05, 0.95))
        else: rec = rng.choice([0.0,0.1,0.3])
    return Genome(w, b, k, rr, rec)

def crossover(a, b, rng):
    w = {f: (a.weights[f] + b.weights[f]) / 2 * rng.uniform(0.8, 1.2) for f in FAMS}
    return Genome(w, rng.choice([a.beta, b.beta]), rng.choice([a.batch, b.batch]),
                  rng.choice([a.refine_ratio, b.refine_ratio]), rng.choice([a.recovery, b.recovery]))

class RealEvaluator:
    def __init__(self, data_dir, seed=20261007):
        d = data.load_all(data_dir)
        self.names = None
        X, names, _ = features.build_features(d["Xtr"], d["feature_names"], use_ratios=True)
        self.X, self.names, self.y = X, names, d["ytr"]
        rng = np.random.RandomState(seed); idx = rng.permutation(len(X)); cut = int(len(X)*0.75)
        self.tr, self.va = idx[:cut], idx[cut:]
        self.cache = {}
        self.evals = 0
    def wmape(self, a, b): return float(np.abs(a - b).sum() / a.sum())
    def score(self, cfg):
        key = space.key(cfg)
        if key in self.cache: return self.cache[key]
        fam = cfg["family"]
        if fam == "catboost":
            m = zoo.make_model({"name":"catboost","loss":cfg["loss"],"depth":cfg["depth"],
                                "iterations":min(cfg["iterations"],250),"lr":cfg["lr"],"l2":cfg["l2"],"bags":1})
        elif fam == "rff_gp":
            m = zoo.make_model({"name":"rff_gp","n_components":256,"gamma":0.05,"alpha":1.0})
        elif fam == "local_gp":
            m = zoo.make_model({"name":"local_gp","n_neighbors":max(5,int(cfg["depth"]*10))})
        else:
            m = zoo.make_model({"name":"learners","family":fam.split(":",1)[1],"target":"latent","representation":"standard"})
            m.feature_names = self.names
        try:
            m.fit(self.X[self.tr], self.y[self.tr]); p = m.predict(self.X[self.va])
            s = 100*(1-0.5*self.wmape(self.y[self.va,0],p[:,0])-0.5*self.wmape(self.y[self.va,1],p[:,1]))
        except Exception:
            s = 0.0
        self.cache[key] = float(s); self.evals += 1
        return float(s)

def run_policy(g, ev, budget, rng, fam_best=None):
    fam_best = dict(fam_best or {})
    counts = {f: 0 for f in FAMS}
    history = []
    for step in range(budget):
        if rng.random() < g.recovery:
            fam = min(FAMS, key=lambda f: counts[f] + rng.random()*0.1)
        else:
            deficit = {f: g.weights[f] * (step+1) - counts[f] for f in FAMS}
            fam = max(deficit, key=lambda f: deficit[f] + rng.uniform(-g.beta, g.beta))
        if fam_best.get(fam) and rng.random() < g.refine_ratio:
            cfg = space.neighbors(fam_best[fam], rng, n=1)[0]; cfg["family"] = fam
        else:
            cfg = {**space.sample(rng), "family": fam}
        s = ev.score(cfg)
        counts[fam] += 1
        if s > fam_best.get(fam, {}).get("_s", -1e9) if isinstance(fam_best.get(fam), dict) else False:
            pass
        if not isinstance(fam_best.get(fam), dict) or s > fam_best[fam].get("_s", -1e9):
            fam_best[fam] = {**cfg, "_s": s}
        history.append(s)
    best = max(history) if history else 0.0
    first = history.index(best)+1 if history else budget
    fitness = best - 0.02*first
    return {"fitness": round(fitness,4), "best": round(best,4), "first_best": first, "history":[round(h,3) for h in history]}

def fixed_genome():
    w = {f: (2.0 if f == "catboost" else 0.5) for f in FAMS}
    return Genome(w, 0.5, 2, 0.7, 0.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--budget", type=int, default=8, help="每个策略的真实评估次数")
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--gens", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="runs/evo")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ev = RealEvaluator(a.data_dir)
    results = {"evo": [], "fixed": [], "round_robin": []}
    for seed in range(a.seeds):
        rng = random.Random(1000+seed)
        pop = [random_genome(rng) for _ in range(a.pop)]
        archive = {}
        for gen in range(a.gens):
            scored = []
            for g in pop:
                r = run_policy(g, ev, a.budget, random.Random(seed), {})
                scored.append((r["fitness"], g, r))
                key = (round(g.beta,1), g.batch)
                if key not in archive or r["fitness"] > archive[key][0]: archive[key] = (r["fitness"], g, r)
            scored.sort(key=lambda t: -t[0])
            elites = [t[1] for t in scored[:max(2, a.pop//3)]]
            newpop = elites[:]
            while len(newpop) < a.pop:
                p1 = rng.choice(elites); p2 = rng.choice(elites)
                child = crossover(p1, p2, rng) if rng.random() < 0.5 else mutate(p1, rng, edits=1+gen)
                newpop.append(child)
            pop = newpop
        best = max(archive.values(), key=lambda t: t[0]) if archive else (0, None, {"best":0,"first_best":a.budget})
        results["evo"].append({"fitness": best[0], "best": best[2]["best"], "first_best": best[2]["first_best"]})
        fg = fixed_genome()
        results["fixed"].append(run_policy(fg, ev, a.budget, random.Random(seed), {}))
        rr = Genome({f: 1.0 for f in FAMS}, 5.0, 2, 0.5, 1.0)
        results["round_robin"].append(run_policy(rr, ev, a.budget, random.Random(seed), {}))
        print(json.dumps({"seed": seed, "evo": results["evo"][-1], "fixed": results["fixed"][-1]["best"],
                          "rr": results["round_robin"][-1]["best"], "evals": ev.evals}, ensure_ascii=False), flush=True)
    def agg(xs, k): return round(float(np.mean([x[k] for x in xs])), 4)
    summary = {"budget": a.budget, "seeds": a.seeds,
               "evo_best_mean": agg(results["evo"], "best"), "evo_first_mean": agg(results["evo"], "first_best"),
               "fixed_best_mean": agg(results["fixed"], "best"), "rr_best_mean": agg(results["round_robin"], "best"),
               "total_real_evals": ev.evals, "results": results}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("evo_best_mean","fixed_best_mean","rr_best_mean","evo_first_mean","total_real_evals")}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()