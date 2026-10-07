"""Finite global interaction-topology search; no external weights/data.
DARTS-inspired first-order edge relaxation and one-pass PT-inspired extraction.
Role-separated optimization belongs to the engine, not this module.
"""
import itertools
import math
import torch
from torch import nn

PAIRS = tuple(itertools.combinations(range(21), 2))
QUOTA = (1, 3)
OPERATOR = "pair_mlp_2_20_20_1_relu"


def _quota(value):
    if isinstance(value, dict):
        value = (value.get("Iron"), value.get("Time"))
    if tuple(value) != QUOTA:
        raise ValueError("fixed target edge quota is Iron1/Time3")
    return QUOTA


def _fit_statistics(fit):
    raw = torch.as_tensor(fit["raw22"], dtype=torch.float32).detach().cpu().clone()
    y = torch.as_tensor(fit["targets"], dtype=torch.float32).detach().cpu().clone()
    if raw.ndim != 2 or raw.shape[1] != 22 or len(raw) < 2 or y.shape != (len(raw), 2):
        raise ValueError("FIT dimensions require raw22 and two targets")
    if not bool(torch.isfinite(raw).all()) or not bool(torch.isfinite(y).all()):
        raise ValueError("nonfinite FIT")
    if not bool(((raw[:, 21] == 0) | (raw[:, 21] == 1)).all()):
        raise ValueError("category must be official spout minus1, values0/1")
    names = list(fit.get("feature_names", ["feature_%02d" % j for j in range(21)]))
    if len(names) == 22:
        names = names[:21]
    if len(names) != 21 or len(set(names)) != 21:
        raise ValueError("21 unique continuous feature names required")
    units = y.abs().mean(0)  # Recompute ONLY from the packet's own labels.
    means_y = y.mean(0)
    if not bool((units > 0).all()) or not bool((means_y > 0).all()):
        raise ValueError("log-link needs positive target means and units")
    scale = raw[:, :21].std(0, unbiased=False)
    scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
    return raw[:, :21].mean(0), scale, units, (means_y / units).log(), names


class Bank(nn.Module):
    """All independent subnets evaluated together; bank axis is not batch."""
    def __init__(self, count, dimensions):
        super().__init__()
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for a, b in zip(dimensions[:-1], dimensions[1:]):
            w = nn.Parameter(torch.empty(count, a, b))
            bias = nn.Parameter(torch.empty(count, b))
            nn.init.uniform_(w, -a ** -.5, a ** -.5)
            nn.init.uniform_(bias, -a ** -.5, a ** -.5)
            self.weights.append(w)
            self.biases.append(bias)
        nn.init.zeros_(self.weights[-1])
        nn.init.zeros_(self.biases[-1])

    def forward(self, x):
        for i, (w, bias) in enumerate(zip(self.weights, self.biases)):
            x = torch.einsum("bmi,mio->bmo", x, w) + bias
            if i + 1 < len(self.weights):
                x = torch.relu(x)
        return x.squeeze(-1)


class _Base(nn.Module):
    def __init__(self, fit, config):
        super().__init__()
        mean, scale, units, intercept, names = _fit_statistics(fit)
        if config.get("link", "log") != "log":
            raise ValueError("this independent graph contract fixes log link")
        _quota(config.get("quota", QUOTA))
        if int(config.get("hidden_width", 20)) != 20:
            raise ValueError("fixed hidden width20")
        self.feature_names = names
        self.register_buffer("fit_mean", mean)
        self.register_buffer("fit_scale", scale)
        self.register_buffer("fit_units", units)
        self.register_buffer("quota", torch.tensor(QUOTA, dtype=torch.float32))
        self.main = Bank(42, [1, 20, 1])
        self.category = nn.Parameter(torch.zeros(2, 2))  # category, target
        self.intercept = nn.Parameter(intercept)

    def _raw(self, raw22):
        raw = torch.as_tensor(raw22, dtype=self.fit_mean.dtype, device=self.fit_mean.device)
        if raw.ndim != 2 or raw.shape[1] != 22:
            raise ValueError("raw22 dimensions")
        if not bool(torch.isfinite(raw).all()):
            raise ValueError("nonfinite raw22")
        if not bool(((raw[:, 21] == 0) | (raw[:, 21] == 1)).all()):
            raise ValueError("spout category0/1 required")
        return raw

    def _base_values(self, raw22):
        raw = self._raw(raw22)
        z = (raw[:, :21] - self.fit_mean) / self.fit_scale
        xx = z[:, None, :].expand(-1, 2, -1).reshape(len(raw), 42, 1)
        main = self.main(xx).reshape(len(raw), 2, 21)
        base = self.intercept + self.category[raw[:, 21].long()] + main.sum(-1)
        return raw, z, main, base

    def _decode(self, latent):
        out = latent.exp() * self.fit_units
        if not bool(torch.isfinite(out).all()):
            raise FloatingPointError("nonfinite unclipped log-link decode")
        return out

    def loss_terms(self, raw22, targets, detach_alpha=False):
        pred = self.forward(raw22, detach_alpha=detach_alpha)
        y = torch.as_tensor(targets, device=pred.device, dtype=pred.dtype)
        if y.shape != pred.shape or not bool(torch.isfinite(y).all()):
            raise ValueError("target dimensions/nonfinite")
        mae = ((pred - y).abs() / self.fit_units).mean()
        return {"loss": mae, "mae": mae}

    @torch.no_grad()
    def diagnostics(self, raw22):
        c = self.components(raw22)
        d = {"kind": type(self).__name__, "parameter_count": sum(p.numel() for p in self.parameters()),
             "weight_parameter_count": sum(p.numel() for p in self.weight_parameters()),
             "architecture_parameter_count": sum(p.numel() for p in self.arch_parameters()),
             "main_output_rms": float(c["main"].square().mean().sqrt()),
             "pair_output_rms": float(c["pairs"].square().mean().sqrt()),
             "log_min": c["latent"].amin(0).tolist(), "log_max": c["latent"].amax(0).tolist(),
             "positive_predictions": bool((c["physical"] > 0).all()),
             "finite": bool(torch.isfinite(c["physical"]).all()),
             "normalization_role": "only supplied training packet, recomputed target units"}
        if hasattr(self, "alpha"):
            pi = self.alpha.softmax(-1)
            d.update(alpha_entropy=(-(pi * pi.clamp_min(torch.finfo(pi.dtype).tiny).log()).sum(-1)).tolist(),
                     alpha_maxabs=float(self.alpha.abs().max()),
                     alpha_top_pairs=[torch.argsort(pi[t], descending=True, stable=True)[:QUOTA[t]].tolist() for t in range(2)])
        return d


class InteractionSupernet(_Base):
    def __init__(self, fit, config):
        super().__init__(fit, config)
        self.pairs = Bank(420, [2, 20, 20, 1])
        self.alpha = nn.Parameter(torch.zeros(2, 210))
        self.register_buffer("pair_indices", torch.tensor(PAIRS, dtype=torch.int64))

    def weight_parameters(self):
        return [p for name, p in self.named_parameters() if name != "alpha"]

    def arch_parameters(self):
        return [self.alpha]

    def _pair_from_z(self, z):
        xx = z[:, self.pair_indices]
        xx = xx[:, None, :, :].expand(-1, 2, -1, -1).reshape(len(z), 420, 2)
        return self.pairs(xx).reshape(len(z), 2, 210)

    def pair_outputs(self, raw22):
        raw = self._raw(raw22)
        return self._pair_from_z((raw[:, :21] - self.fit_mean) / self.fit_scale)

    def components(self, raw22, detach_alpha=False):
        raw, z, main, base = self._base_values(raw22)
        pair = self._pair_from_z(z)
        alpha = self.alpha.detach() if detach_alpha else self.alpha
        pi = alpha.softmax(-1)
        contribution = pair * (self.quota[:, None] * pi)[None, :, :]
        latent = base + contribution.sum(-1)
        return {"base_latent": base, "main": main, "pairs": pair,
                "edge_contributions": contribution, "pi": pi,
                "latent": latent, "physical": self._decode(latent)}

    def forward(self, raw22, detach_alpha=False):
        return self.components(raw22, detach_alpha)["physical"]

    def forward_without_edge(self, raw22, target, pair_id):
        if target not in (0, 1) or not 0 <= pair_id < 210:
            raise ValueError("edge")
        c = self.components(raw22)
        latent = c["latent"].clone()
        latent[:, target] -= c["edge_contributions"][:, target, pair_id]
        return self._decode(latent)


def _validated_edges(graph):
    _quota(graph.get("quota", QUOTA))
    edges = graph.get("edges")
    if not isinstance(edges, list) or len(edges) != 4:
        raise ValueError("hard graph must contain four edges")
    parsed = []
    for edge in edges:
        t, e = int(edge["target"]), int(edge["pair_id"])
        if t not in (0, 1) or not 0 <= e < 210:
            raise ValueError("illegal target/pair")
        if "fields" in edge and tuple(edge["fields"]) != PAIRS[e]:
            raise ValueError("pair ID and field indices disagree")
        if edge.get("operator", OPERATOR) != OPERATOR:
            raise ValueError("operator outside finite grammar")
        parsed.append((t, e))
    if len(set(parsed)) != 4 or tuple(sum(t == target for t, _ in parsed) for target in (0, 1)) != QUOTA:
        raise ValueError("duplicate edges or invalid target quota")
    return sorted(parsed)


class HardInteractionModel(_Base):
    def __init__(self, fit, graph, config):
        super().__init__(fit, config)
        edges = _validated_edges(graph)
        # Count4 regardless of edge identities: common slot initialization.
        self.pairs = Bank(4, [2, 20, 20, 1])
        self.register_buffer("pair_indices", torch.tensor([PAIRS[e] for _, e in edges], dtype=torch.int64))
        self.register_buffer("pair_targets", torch.tensor([t for t, _ in edges], dtype=torch.int64))
        self.register_buffer("selected_pair_ids", torch.tensor([e for _, e in edges], dtype=torch.int64))
        self.register_buffer("assignment", torch.tensor([[float(t == c) for c in (0, 1)] for t, _ in edges]))
        for edge in graph["edges"]:
            if "feature_names" in edge and list(edge["feature_names"]) != [self.feature_names[j] for j in PAIRS[int(edge["pair_id"])]]:
                raise ValueError("graph feature names do not match FIT schema")

    def weight_parameters(self):
        return list(self.parameters())

    def arch_parameters(self):
        return []

    def pair_outputs(self, raw22):
        raw = self._raw(raw22)
        z = (raw[:, :21] - self.fit_mean) / self.fit_scale
        return self.pairs(z[:, self.pair_indices])  # [batch,4]

    def components(self, raw22, detach_alpha=False):
        raw, z, main, base = self._base_values(raw22)
        pair = self.pairs(z[:, self.pair_indices])
        # Dense4x2 multiply avoids nondeterministic CUDA scatter accumulation.
        latent = base + pair @ self.assignment
        return {"base_latent": base, "main": main, "pairs": pair,
                "latent": latent, "physical": self._decode(latent)}

    def forward(self, raw22, detach_alpha=False):
        return self.components(raw22)["physical"]

    def initial_tensors(self):
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters()}


def _factory(constructor, config):
    # Factory seed does not consume the caller's sampler/global RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(config.get("seed", 742)))
        return constructor()


def create_supernet(fit_A, config):
    return _factory(lambda: InteractionSupernet(fit_A, config), config)


def create_hard_model(full_fit, graph, config, shared_initial_tensors=None):
    model = _factory(lambda: HardInteractionModel(full_fit, graph, config), config)
    if shared_initial_tensors is not None:
        own = dict(model.named_parameters())
        if set(shared_initial_tensors) != set(own):
            raise ValueError("shared slot initialization schema; supernet weights forbidden")
        with torch.no_grad():
            for name, param in own.items():
                value = torch.as_tensor(shared_initial_tensors[name], dtype=param.dtype, device=param.device)
                if value.shape != param.shape or not bool(torch.isfinite(value).all()):
                    raise ValueError("shared initialization shape/nonfinite")
                if name in ("category", "intercept", "main.weights.1", "main.biases.1", "pairs.weights.2", "pairs.biases.2") and not torch.equal(value, param):
                    raise ValueError("shared tensors must retain fresh zero-head function")
                param.copy_(value)
    return model


@torch.no_grad()
def extract_hard_graph(model, features_B, targets_B, quota=QUOTA):
    if not isinstance(model, InteractionSupernet):
        raise TypeError("extraction requires global interaction supernet")
    _quota(quota)
    c = model.components(features_B)
    y = torch.as_tensor(targets_B, dtype=c["physical"].dtype, device=c["physical"].device)
    if y.shape != c["physical"].shape or len(y) == 0 or not bool(torch.isfinite(y).all()):
        raise ValueError("B targets shape/nonfinite")
    base_risk = ((c["physical"] - y).abs() / model.fit_units).mean(0)
    # [B,2,210]: remove each edge in latent coordinates, no renormalization.
    removed = (c["latent"][:, :, None] - c["edge_contributions"]).exp() * model.fit_units[None, :, None]
    if not bool(torch.isfinite(removed).all()):
        raise FloatingPointError("nonfinite removed-edge decode")
    deletion_risk = ((removed - y[:, :, None]).abs() / model.fit_units[None, :, None]).mean(0)
    delta = deletion_risk - base_risk[:, None]
    values = delta.cpu().tolist()
    edges = []
    for t, k in enumerate(QUOTA):
        ids = sorted(range(210), key=lambda e: (-values[t][e], e))[:k]
        for e in ids:
            edges.append({"target": t, "pair_id": e, "fields": list(PAIRS[e]),
                          "feature_names": [model.feature_names[j] for j in PAIRS[e]],
                          "operator": OPERATOR, "removal_delta": values[t][e]})
    return {"schema": "hard_interaction_graph_v1", "quota": list(QUOTA), "edges": edges,
            "removal_delta": values, "base_risk_by_target": base_risk.cpu().tolist(),
            "deletion_risk": deletion_risk.cpu().tolist(),
            "selected_nonpositive": [e["removal_delta"] <= 0 for e in edges],
            "extraction": "one-pass latent edge deletion, no renormalization; B-only proxy",
            "fresh_retraining_required": True, "predicted_gain": None}
