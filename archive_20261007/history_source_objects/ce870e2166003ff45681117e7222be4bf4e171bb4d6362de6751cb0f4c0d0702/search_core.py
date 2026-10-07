"""Bounded learned ranking and evolutionary feature-DAG generation.

The grammar and mutation algorithm are authored code. A supervised linear
ranker learns from completed, same-development-world OOF observations. It is
not RL, GRPO, an LLM, or unrestricted invention of source code.
"""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path
import numpy as np

OPS = ("identity", "signed_log", "square", "tanh", "sum", "diff", "product", "safe_ratio")
UNARY = set(OPS[:4])
WIDTHS = (32, 64, 96)
DEPTHS = (1, 2, 3)
HEADS = ("shared", "split")
ACTIVATIONS = ("silu", "tanh")
MAX_NODES = 8
MAX_DEPTH = 3

def canonical(spec):
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))

def identity(spec):
    return hashlib.sha256(canonical(spec).encode()).hexdigest()

def validate_spec(spec, n_inputs):
    nodes = spec["nodes"]
    if not 3 <= len(nodes) <= MAX_NODES: raise ValueError("node-count contract")
    depth = [0] * n_inputs
    for j, node in enumerate(nodes):
        if node["op"] not in OPS: raise ValueError("unknown operation")
        parents = node["parents"]
        if len(parents) != (1 if node["op"] in UNARY else 2): raise ValueError("arity")
        if any(type(v) is not int or not 0 <= v < n_inputs + j for v in parents): raise ValueError("not a DAG")
        d = 1 + max(depth[v] for v in parents)
        if d > MAX_DEPTH: raise ValueError("DAG depth contract")
        depth.append(d)
    if not spec["outputs"] or any(v < n_inputs or v >= n_inputs + len(nodes) for v in spec["outputs"]): raise ValueError("feature outputs")
    head = spec["head"]
    if head["width"] not in WIDTHS or head["depth"] not in DEPTHS or head["kind"] not in HEADS or head["activation"] not in ACTIVATIONS: raise ValueError("head grammar")
    return True

def random_spec(rng, n_inputs):
    count = int(rng.integers(3, MAX_NODES + 1)); nodes = []; depths = [0] * n_inputs
    for j in range(count):
        op = str(rng.choice(OPS)); eligible = [k for k, d in enumerate(depths) if d < MAX_DEPTH]
        ps = [int(v) for v in rng.choice(eligible, size=1 if op in UNARY else 2)]
        nodes.append({"op": op, "parents": ps}); depths.append(1 + max(depths[k] for k in ps))
    spec = {"nodes": nodes, "outputs": list(range(n_inputs, n_inputs + count)),
            "head": {"width": int(rng.choice(WIDTHS)), "depth": int(rng.choice(DEPTHS)), "kind": str(rng.choice(HEADS)), "activation": str(rng.choice(ACTIVATIONS))}}
    validate_spec(spec, n_inputs); return spec

def mutate_spec(base, rng, n_inputs):
    # Regenerate a suffix to preserve references; mutations can change both
    # feature programs and the prediction head. No fixed architecture schedule.
    spec = copy.deepcopy(base)
    cut = int(rng.integers(len(spec["nodes"])))
    fresh = random_spec(rng, n_inputs)
    spec["nodes"] = spec["nodes"][:cut] + fresh["nodes"][cut:]
    # References from the regenerated suffix may exceed its available prefix;
    # regenerate invalid programs, rather than silently repairing semantics.
    if rng.random() < .7: spec["head"] = fresh["head"]
    spec["outputs"] = list(range(n_inputs, n_inputs + len(spec["nodes"])))
    try: validate_spec(spec, n_inputs)
    except ValueError: return fresh
    return spec

def encoding(spec, n_inputs):
    # Action-specific indicators: node position / operation / source operand,
    # plus independently learned head choices, rather than one union update.
    block = len(OPS) + 2 * (n_inputs + MAX_NODES)
    v = np.zeros(MAX_NODES * block + len(WIDTHS) + len(DEPTHS) + len(HEADS) + len(ACTIVATIONS) + 2, dtype=np.float64)
    for j, node in enumerate(spec["nodes"]):
        offset = j * block; v[offset + OPS.index(node["op"])] = 1
        for p, source in enumerate(node["parents"]): v[offset + len(OPS) + p * (n_inputs + MAX_NODES) + source] = 1
    offset = MAX_NODES * block
    for name, choices in (("width", WIDTHS), ("depth", DEPTHS), ("kind", HEADS), ("activation", ACTIVATIONS)):
        v[offset + choices.index(spec["head"][name])] = 1; offset += len(choices)
    v[-2:] = [len(spec["nodes"]) / MAX_NODES, 1.0]
    return v

class SupervisedRankController:
    """Supervised pairwise ranker, trained only on completed real OOF scores."""
    def __init__(self, world_id, n_inputs, seed):
        self.world_id = str(world_id); self.n_inputs = n_inputs
        self.rng = np.random.default_rng(seed)
        size = encoding(random_spec(np.random.default_rng(0), n_inputs), n_inputs).size
        self.coef = np.zeros(size); self.m = np.zeros(size); self.v = np.zeros(size); self.adam_step = 0
        self.history = []; self.update_trace = []

    def logits(self, specs):
        return np.stack([encoding(s, self.n_inputs) for s in specs]) @ self.coef

    def propose(self, group=10, pool_size=96):
        if group < 10: raise ValueError("20-thread contract requires at least 10 candidates")
        before_rng = copy.deepcopy(self.rng.bit_generator.state)
        elites = sorted(self.history, key=lambda r: r["utility"], reverse=True)[:6]
        pool = {}; attempts = 0
        while len(pool) < pool_size and attempts < pool_size * 20:
            attempts += 1
            if elites and self.rng.random() < .75:
                base = elites[int(self.rng.integers(len(elites)))]["spec"]
                spec = mutate_spec(base, self.rng, self.n_inputs)
            else: spec = random_spec(self.rng, self.n_inputs)
            pool[identity(spec)] = spec
        specs = list(pool.values()); raw_logits = self.logits(specs)
        # Explicit novelty exploration persists even if the learned scores
        # become concentrated. This schedule is administrative, not learned stop.
        scale = max(float(np.std(raw_logits)), 1e-6)
        normalized = np.clip(raw_logits / scale, -8, 8)
        prob = np.exp(normalized - np.max(normalized)); prob /= prob.sum()
        prob = .8 * prob + .2 / len(specs)
        picks = self.rng.choice(len(specs), size=group, replace=False, p=prob)
        chosen = [specs[int(k)] for k in picks]
        return chosen, {"world_id": self.world_id, "sampler_rng_before": before_rng,
                        "sampler_rng_after": copy.deepcopy(self.rng.bit_generator.state),
                        "proposal_pool": specs, "prior_logits": raw_logits.tolist(), "sample_probabilities": prob.tolist(),
                        "selected_pool_indices": [int(k) for k in picks], "model_state_sha256": self.state_hash()}

    def observe(self, records, epochs=80):
        prior = self.coef.copy(); validated = []
        for record in records:
            if record["world_id"] != self.world_id: raise ValueError("cross-world feedback forbidden")
            if record["completed_inner_folds"] != 3 or not record["oof_complete"]: raise ValueError("partial feedback forbidden")
            if not np.isfinite(record["utility"]): raise ValueError("nonfinite score")
            validate_spec(record["spec"], self.n_inputs); validated.append(copy.deepcopy(record))
        self.history.extend(validated)
        x = np.stack([encoding(r["spec"], self.n_inputs) for r in self.history]); utility = np.asarray([r["utility"] for r in self.history])
        pairs = [(a,b) for a in range(len(utility)) for b in range(a) if abs(utility[a]-utility[b]) > 1e-10]
        if pairs:
            # Bounded supervised optimization. Labels are orderings of actual
            # same-world observations, never unseen branch scores.
            a,b = np.asarray(pairs, int).T; dx = x[a]-x[b]; label = np.sign(utility[a]-utility[b])
            for _ in range(epochs):
                margin = np.clip(label * (dx @ self.coef), -30, 30)
                gradient = -(dx * (label / (1 + np.exp(margin)))[:,None]).mean(0) + .01*self.coef
                self.adam_step += 1; self.m = .9*self.m + .1*gradient; self.v = .999*self.v + .001*gradient**2
                self.coef -= .03*(self.m/(1-.9**self.adam_step))/(np.sqrt(self.v/(1-.999**self.adam_step))+1e-8)
        changed = np.flatnonzero(np.abs(self.coef-prior)>1e-12)
        out = {"world_id": self.world_id, "training_kind": "supervised_pairwise_ranking", "new_observations": len(validated),
               "observed_pairs": len(pairs), "coefficient_prior": prior.tolist(), "coefficient_post": self.coef.tolist(),
               "changed_action_coefficient_indices": changed.tolist(), "optimizer_adam_step": self.adam_step,
               "history_size": len(self.history), "sampler_rng_state": copy.deepcopy(self.rng.bit_generator.state)}
        self.update_trace.append(out); return out

    def state(self):
        return {"schema": "strict_program_controller_v12", "world_id": self.world_id, "n_inputs": self.n_inputs,
                "coef": self.coef.tolist(), "adam_m": self.m.tolist(), "adam_v": self.v.tolist(), "adam_step": self.adam_step,
                "sampler_rng": copy.deepcopy(self.rng.bit_generator.state), "history": self.history, "update_trace": self.update_trace}

    def state_hash(self): return hashlib.sha256(canonical(self.state()).encode()).hexdigest()
    def save(self, path): Path(path).write_text(json.dumps(self.state(), indent=2), encoding="utf-8")
    @classmethod
    def restore(cls, path):
        state = json.loads(Path(path).read_text(encoding="utf-8")); obj = cls(state["world_id"], state["n_inputs"], 0)
        obj.coef = np.asarray(state["coef"]); obj.m = np.asarray(state["adam_m"]); obj.v = np.asarray(state["adam_v"])
        obj.adam_step = state["adam_step"]; obj.rng.bit_generator.state = state["sampler_rng"]
        obj.history = state["history"]; obj.update_trace = state["update_trace"]; return obj

class FeatureDAG:
    """Every normalization and clipping statistic is fit on training FIT only."""
    def __init__(self, spec): self.spec = copy.deepcopy(spec); self.statistics = None
    @staticmethod
    def operation(op, operands):
        a = operands[0]
        if op == "identity": return a
        if op == "signed_log": return np.sign(a)*np.log1p(np.abs(a))
        if op == "square": return a*a
        if op == "tanh": return np.tanh(a)
        b = operands[1]
        if op == "sum": return a+b
        if op == "diff": return a-b
        if op == "product": return a*b
        return a/(np.abs(b)+.25)
    @staticmethod
    def fit_statistics(x):
        lo,hi = np.quantile(x, [.005,.995], axis=0); z = np.clip(x,lo,hi)
        return {"lo": lo.tolist(), "hi": hi.tolist(), "mu": z.mean(0).tolist(), "sd": np.maximum(z.std(0),1e-5).tolist()}
    @staticmethod
    def transform(x, s): return (np.clip(np.nan_to_num(x),s["lo"],s["hi"])-s["mu"])/s["sd"]
    def fit_transform(self, x):
        x = np.asarray(x, np.float64); validate_spec(self.spec,x.shape[1]); raw = self.fit_statistics(x)
        values = [v for v in self.transform(x,raw).T]; node_stats=[]
        for node in self.spec["nodes"]:
            z = self.operation(node["op"],[values[k] for k in node["parents"]])[:,None]
            s = self.fit_statistics(z); node_stats.append(s); values.append(self.transform(z,s)[:,0])
        self.statistics={"raw":raw,"nodes":node_stats,"n_inputs":x.shape[1]}
        return np.stack([values[k] for k in self.spec["outputs"]],1).astype(np.float32)
    def transform_query(self,x):
        if self.statistics is None: raise ValueError("not fitted")
        values = [v for v in self.transform(np.asarray(x,np.float64),self.statistics["raw"]).T]
        for node,s in zip(self.spec["nodes"],self.statistics["nodes"]):
            z=self.operation(node["op"],[values[k] for k in node["parents"]])[:,None]; values.append(self.transform(z,s)[:,0])
        return np.stack([values[k] for k in self.spec["outputs"]],1).astype(np.float32)
