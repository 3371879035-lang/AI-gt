"""方向插件：统一 sampler 接口（一个框架 + 多个方向插件）。"""
from __future__ import annotations
import random
from . import space
from .competition_adapter import CompetitionSpace
from .self_explore import SelfSpace

FAMS = ["catboost", "rff_gp", "local_gp"]

class RecipeSpace:
    name = "recipes"
    def __init__(self, families=None): self.families = families or FAMS
    def sample(self, n, rng, ledger=None):
        return [{**space.sample(rng), "family": rng.choice(self.families)} for _ in range(n)]

class DirectionSpace:
    name = "directions"
    def __init__(self, families=None, transforms=("raw", "log"), ratios=(0, 1)):
        self.families = families or FAMS
        self.dirs = [(f, t, r) for f in self.families for t in transforms for r in ratios]
    def sample(self, n, rng, ledger=None):
        out = []
        for _ in range(n):
            f, t, r = rng.choice(self.dirs)
            out.append({**space.sample(rng), "family": f, "target_transform": t, "ratios": r})
        return out

class EvolutionSpace:
    name = "evolution"
    def __init__(self, families=None): self.families = families or FAMS
    def sample(self, n, rng, ledger=None):
        nodes = [x for x in (ledger.nodes if ledger else []) if x.status == "accepted" and "score" in x.metrics]
        out = []
        for _ in range(n):
            if nodes and rng.random() < 0.7:
                base = max(nodes, key=lambda x: x.metrics["score"]).cfg
                c = space.neighbors(base, rng, n=1)[0]; c["family"] = base["family"]
            else:
                c = {**space.sample(rng), "family": rng.choice(self.families)}
            out.append(c)
        return out

# registry 定义移到文件末尾（PipelineSpace 之后）

def get_space(name: str):
    if name not in _REGISTRY: raise ValueError(f"unknown space: {name}")
    return _REGISTRY[name]()

class PipelineSpace:
    name = "pipeline"
    def __init__(self, families=None): self.families = families or FAMS
    def sample(self, n, rng, ledger=None):
        return [{**space.sample(rng), "family": rng.choice(self.families), "time_family": rng.choice(self.families)} for _ in range(n)]

_REGISTRY = {"recipes": RecipeSpace, "directions": DirectionSpace, "evolution": EvolutionSpace, "pipeline": PipelineSpace, "competition": CompetitionSpace, "self": SelfSpace}
