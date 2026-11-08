"""Dream 代理：在已实现的实验账本上拟合响应面，预测未见配方的收益并给出不确定性。"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from . import space

class DreamSurrogate:
    def __init__(self, n_estimators=200, beta=1.0, seed=891):
        self.n_estimators, self.beta, self.seed = n_estimators, beta, seed
        self.models = []

    def fit(self, ledger):
        rows = [n for n in ledger.nodes if "score" in n.metrics and "iron" in n.metrics and "time" in n.metrics]
        if len(rows) < 5:
            return False
        X = np.array([space.to_vector(n.cfg) for n in rows])
        Y = np.array([[n.metrics["iron"], n.metrics["time"], n.metrics["score"]] for n in rows])
        self.models = [RandomForestRegressor(n_estimators=self.n_estimators, min_samples_leaf=2,
                                             random_state=self.seed + j).fit(X, Y[:, j]) for j in range(3)]
        return True

    def predict(self, cfgs):
        if not self.models:
            return None, None
        X = np.array([space.to_vector(c) for c in cfgs])
        means = np.column_stack([m.predict(X) for m in self.models])
        # 用各棵树的分歧估计不确定性（score 维度）
        trees = np.stack([t.predict(X) for t in self.models[2].estimators_])
        std = trees.std(axis=0)
        return means, std

    def propose(self, ledger, n=8, pool_size=4096, rng=None, novelty_bonus=0.05):
        """Dream：在大候选池上按 UCB(mean_score + beta*std) 采样，去重、惩罚已覆盖家族。"""
        import random
        rng = rng or random.Random(self.seed)
        pool = [space.sample(rng) for _ in range(pool_size)]
        pool = [c for c in pool if not ledger.is_duplicate(c)]
        stats = ledger.family_stats()
        scored = []
        if self.models:
            means, std = self.predict(pool)
            for c, m, s in zip(pool, means, std):
                fam = stats.get(c["family"], {"n": 0})
                bonus = novelty_bonus if fam["n"] == 0 else 0.0
                ucb = m[2] + self.beta * s + bonus
                scored.append((ucb, c, m))
            scored.sort(key=lambda t: -t[0])
            return [c for _, c, _ in scored[:n]]
        rng.shuffle(pool)
        return pool[:n]