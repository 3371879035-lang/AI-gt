"""Joint target/latent predictive coding, independent of the older denoiser.

The state contains group latents and two candidate standardized log targets.
Inference minimizes an explicit target-conditioned compatibility energy; it
never receives query labels, artificial noise, or batch-fit statistics.
The training objective is physical-target WMAPE through those same updates.
All scalers and bounds are fitted exclusively on the supplied training rows.
"""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch import nn


def _partition(config, n):
    groups = config.get("feature_groups")
    if groups is None:
        count = min(4, n)
        groups = [list(range(i*n//count, (i+1)*n//count)) for i in range(count)]
    elif isinstance(groups, dict):
        groups = list(groups.values())
    groups = [list(map(int, group)) for group in groups]
    if not groups or any(not g for g in groups) or sorted(sum(groups, [])) != list(range(n)):
        raise ValueError("feature_groups must partition each feature exactly once")
    return groups


def metric(y, p):
    y, p = np.asarray(y), np.asarray(p)
    w = np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return {"wmape_iron": float(w[0]), "wmape_time": float(w[1]), "score": float(100-50*w.sum())}


class JointEnergyNetwork(nn.Module):
    def __init__(self, config, n_features):
        super().__init__()
        self.config = dict(config)
        self.groups = _partition(config, n_features)
        self.dim = int(config.get("dim", 12))
        if self.dim < 2:
            raise ValueError("dim must be at least two")
        self.steps = int(config.get("target_steps", config.get("pc_steps", 3)))
        self.target_step = float(config.get("target_step_size", .2))
        self.latent_step = float(config.get("latent_step_size", .2))
        if self.steps < 0 or self.target_step < 0 or self.latent_step < 0:
            raise ValueError("Steps and step sizes must be nonnegative")
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(len(g), self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
            for g in self.groups])
        self.identities = nn.Parameter(torch.randn(len(self.groups), self.dim)*.03)
        self.use_attention = bool(config.get("attention", False))
        if self.use_attention:
            heads = int(config.get("heads", 2))
            if self.dim % heads:
                raise ValueError("dim must be divisible by heads")
            self.attention = nn.MultiheadAttention(self.dim, heads, dropout=0., batch_first=True)
            self.attention_norm = nn.LayerNorm(self.dim)
        self.initial_head = nn.Sequential(nn.Linear(len(self.groups)*self.dim, 16), nn.SiLU(), nn.Linear(16, 2))
        self.group_target_heads = nn.ModuleList([nn.Linear(self.dim, 2) for _ in self.groups])
        # D(z,t) explicitly depends on the inferred target and its interaction
        # with the group latent; a bare decoder D(z) is not target compatibility.
        self.decoders = nn.ModuleList([
            nn.Sequential(nn.Linear(self.dim+4, self.dim), nn.SiLU(), nn.Linear(self.dim, len(g)))
            for g in self.groups])
        nn.init.zeros_(self.initial_head[-1].weight)
        nn.init.zeros_(self.initial_head[-1].bias)
        for head in self.group_target_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        # Begin at the train-only target location (or legal parent); the target
        # conditioning is learned, rather than imposing a random initial drift.
        for decoder in self.decoders:
            with torch.no_grad():
                decoder[0].weight[:, self.dim:] = 0

    def encode(self, x):
        z = torch.stack([encoder(x[:, group]) for encoder, group in zip(self.encoders, self.groups)], 1)
        z = z + self.identities
        if self.use_attention:
            mixed, _ = self.attention(z, z, z, need_weights=False)
            z = self.attention_norm(z + mixed)
        return z

    def group_targets(self, z):
        return torch.stack([head(z[:, j]) for j, head in enumerate(self.group_target_heads)], 1)

    def initial_target(self, x, z):
        return self.initial_head(z.flatten(1))

    def target_estimates(self, x, z):
        return self.group_targets(z)

    def energy_components(self, x, z, target, anchor):
        compatible = .5*(self.target_estimates(x,z)-target[:, None, :]).square().mean((1, 2))
        anchored = .5*(z-anchor).square().mean((1, 2))
        reconstruction = []
        for j, (decoder, group) in enumerate(zip(self.decoders, self.groups)):
            conditional = torch.cat([z[:, j], target, z[:, j, :2]*target], 1)
            reconstruction.append(.5*(decoder(conditional)-x[:, group]).square().mean(1))
        reconstruction = torch.stack(reconstruction, 1).mean(1)
        return {"target_compatibility": compatible, "latent_anchor": anchored,
                "target_conditioned_reconstruction": reconstruction}

    def energy(self, x, z, target, anchor):
        terms = self.energy_components(x, z, target, anchor)
        return (float(self.config.get("compat_energy_weight", 1.))*terms["target_compatibility"]
                + float(self.config.get("anchor_energy_weight", 1.))*terms["latent_anchor"]
                + float(self.config.get("reconstruction_energy_weight", .1))*terms["target_conditioned_reconstruction"])

    def infer(self, x, steps=None, diagnostics=False):
        steps = self.steps if steps is None else int(steps)
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        # Autograd computes dE/d(z,t), also in an outer no_grad inference call.
        # Parameter gradients are never accumulated by prediction.
        differentiable = bool(self.training and torch.is_grad_enabled())
        with torch.enable_grad():
            anchor = self.encode(x)
            target = self.initial_target(x,anchor)
            initial_target = target
            # Independent state nodes are essential: dE/dz must hold the
            # candidate target fixed, not differentiate through t0=head(z0).
            # Cloning preserves the encoder gradient while making z a sibling
            # of t in the inference graph instead of its ancestor.
            state = anchor.clone()
            if differentiable:
                # A frozen encoder still needs independent latent-state
                # derivatives for PC inference; it is not a trainable weight.
                if not state.requires_grad:
                    state.requires_grad_(True)
                if not target.requires_grad:
                    target.requires_grad_(True)
            if not differentiable:
                anchor = anchor.detach()
                state = state.detach().requires_grad_(True)
                target = target.detach().requires_grad_(True)
            trajectory = []
            for k in range(steps+1):
                energy = self.energy(x, state, target, anchor)
                if diagnostics:
                    components = self.energy_components(x, state, target, anchor)
                    trajectory.append({"step": k, "energy": float(energy.detach().mean()),
                        "latent_movement": float((state-anchor).detach().square().mean().sqrt()),
                        "target_movement": float((target-initial_target).detach().square().mean().sqrt()),
                        **{name: float(value.detach().mean()) for name, value in components.items()}})
                if k == steps:
                    break
                dz, dt = torch.autograd.grad(energy.sum(), (state, target), create_graph=differentiable)
                state = state-self.latent_step*dz
                target = target-self.target_step*dt
                if not differentiable:
                    state = state.detach().requires_grad_(True)
                    target = target.detach().requires_grad_(True)
            if not differentiable:
                target = target.detach()
        return (target, trajectory) if diagnostics else target

    def forward(self, x):
        return self.infer(x)

    def supervised_terms(self, x, true_target):
        """Training-only true-target compatibility; never invoked by predict."""
        z = self.encode(x)
        direct = self.initial_target(x,z)
        terms = self.energy_components(x, z, true_target, z)
        return direct, self.target_estimates(x,z), terms


class JointPredictiveCoding:
    def __init__(self, config, names, seed):
        self.config, self.names, self.seed = dict(config), list(names), int(seed)
        self.origin = self.config.get("origin", "independent")
        if self.origin not in ("independent", "parent"):
            raise ValueError("origin must be independent or parent")
        self.use_parent_context = bool(self.config.get("parent_context", False))
        self.weights = np.asarray(self.config.get("task_weights", [1., 1.]), float)
        if self.weights.shape != (2,) or (self.weights < 0).any() or self.weights.sum() <= 0:
            raise ValueError("task_weights must be two nonnegative values with a positive sum")

    def values(self, x, parent=None):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != len(self.names) or not np.isfinite(x).all():
            raise ValueError("Finite named input features required")
        if self.origin == "parent" or self.use_parent_context or (self.weights == 0).any():
            parent = np.asarray(parent, float)
            if parent.shape != (len(x), 2) or not np.isfinite(parent).all() or (parent <= 0).any():
                raise ValueError("Finite positive legal parent predictions required")
        return np.column_stack([x, np.log(parent)]) if self.use_parent_context else x

    def initialize(self, x, y, parent=None):
        y = np.asarray(y, float)
        if y.shape != (len(x), 2) or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError("Positive two-target training observations required")
        values = self.values(x, parent)
        self.feature_mean = values.mean(0)
        self.feature_scale = np.maximum(values.std(0), 1e-6)
        raw_target = np.log(y/np.asarray(parent)) if self.origin == "parent" else np.log(y)
        self.target_location = np.zeros(2) if self.origin == "parent" else np.median(raw_target, axis=0)
        self.target_scale = np.maximum(raw_target.std(0), .01)
        self.train_mean_y = y.mean(0)
        self.log_lower = np.log(y.min(0)*.25)
        self.log_upper = np.log(y.max(0)*4.)
        config = copy.deepcopy(self.config)
        if self.use_parent_context and config.get("feature_groups") is not None:
            groups = config["feature_groups"]
            if isinstance(groups, dict):
                groups["predicted_parent"] = list(range(len(self.names), len(self.names)+2))
            else:
                groups.append(list(range(len(self.names), len(self.names)+2)))
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        self.network = JointEnergyNetwork(config, values.shape[1])
        return ((raw_target-self.target_location)/self.target_scale).astype(np.float32)

    def transform(self, x, parent=None):
        return ((self.values(x, parent)-self.feature_mean)/self.feature_scale).astype(np.float32)

    def _physical_tensor(self, coordinate, parent=None):
        logp = (coordinate*coordinate.new_tensor(self.target_scale)
                + coordinate.new_tensor(self.target_location))
        if self.origin == "parent":
            logp = logp + torch.log(parent)
        logp = torch.maximum(torch.minimum(logp, coordinate.new_tensor(self.log_upper)),
                             coordinate.new_tensor(self.log_lower))
        return logp.exp()

    def predict_with_steps(self, x, parent=None, steps=None, diagnostics=False):
        tx = torch.from_numpy(self.transform(x, parent))
        tp = None if parent is None else torch.tensor(np.asarray(parent), dtype=torch.float32)
        self.network.eval()
        with torch.no_grad():
            result = self.network.infer(tx, steps, diagnostics)
            coordinate, trajectory = result if diagnostics else (result, None)
            out = self._physical_tensor(coordinate, tp).numpy().astype(float)
        if (self.weights == 0).any():
            out[:, self.weights == 0] = np.asarray(parent)[:, self.weights == 0]
        if not np.isfinite(out).all() or (out <= 0).any():
            raise FloatingPointError("Invalid joint-PC prediction")
        return (out, trajectory) if diagnostics else out

    def predict(self, x, parent=None):
        return self.predict_with_steps(x, parent)

    def state_dict(self):
        return self.network.state_dict()

    def transform_manifest(self):
        return {"config": self.config, "names": self.names, "seed": self.seed, "origin": self.origin,
            "feature_mean": self.feature_mean.tolist(), "feature_scale": self.feature_scale.tolist(),
            "target_location": self.target_location.tolist(), "target_scale": self.target_scale.tolist(),
            "train_mean_y": self.train_mean_y.tolist(), "log_lower": self.log_lower.tolist(),
            "log_upper": self.log_upper.tolist(), "parameter_count": sum(p.numel() for p in self.network.parameters()),
            "decoder_target_conditioning_weight_norm": float(torch.stack([
                d[0].weight[:, self.network.dim:].detach().square().sum() for d in self.network.decoders]).sum().sqrt()),
            "objective": "physical WMAPE through joint target-latent energy updates plus supervised direct/group heads",
            "energy": "target compatibility + latent anchor + target-conditioned input reconstruction",
            "query_labels_used": False, "scaler_fit_scope": "supplied training rows only"}

    def save(self, path):
        torch.save({"manifest": self.transform_manifest(), "network": self.network.state_dict()}, path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        m = saved["manifest"]
        obj = cls(m["config"], m["names"], m["seed"])
        for key in ("feature_mean", "feature_scale", "target_location", "target_scale", "train_mean_y", "log_lower", "log_upper"):
            setattr(obj, key, np.asarray(m[key], float))
        cfg = copy.deepcopy(obj.config)
        if obj.use_parent_context and cfg.get("feature_groups") is not None:
            extra = list(range(len(obj.names), len(obj.names)+2))
            if isinstance(cfg["feature_groups"], dict): cfg["feature_groups"]["predicted_parent"] = extra
            else: cfg["feature_groups"].append(extra)
        obj.network = JointEnergyNetwork(cfg, len(obj.feature_mean))
        obj.network.load_state_dict(saved["network"])
        obj.network.eval()
        return obj


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None,
                model_class=JointPredictiveCoding):
    """Inner selection OR fixed-epoch refit; the latter needs no query labels."""
    refit = selected_settings is not None
    if not refit and selection_y is None:
        raise ValueError("Internal selection labels required when settings are not fixed")
    model = model_class(config, names, seed)
    target = model.initialize(x, y, parent)
    if refit:
        if "target_steps" in selected_settings and int(selected_settings["target_steps"]) != model.network.steps:
            raise ValueError("Fixed refit target_steps must match the internally selected recipe")
        if "origin" in selected_settings and selected_settings["origin"] != model.origin:
            raise ValueError("Fixed refit origin must match the internally selected recipe")
    tx = torch.from_numpy(model.transform(x, parent))
    ty = torch.tensor(np.asarray(y), dtype=torch.float32)
    tt = torch.from_numpy(target)
    tp = None if parent is None else torch.tensor(np.asarray(parent), dtype=torch.float32)
    weights = torch.tensor(model.weights/model.weights.sum(), dtype=torch.float32)
    denominator = torch.tensor(model.train_mean_y, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=float(config.get("lr", .002)),
                                  weight_decay=float(config.get("weight_decay", .01)))
    generator = torch.Generator().manual_seed(int(seed)+97)
    limit = int(selected_settings["epochs"] if refit else config.get("max_epochs", 150))
    if limit < 0:
        raise ValueError("epochs must be nonnegative")
    interval, patience = int(config.get("eval_every", 5)), int(config.get("patience", 25))
    batch = int(config.get("batch_size", 128))
    if interval <= 0 or batch <= 0:
        raise ValueError("eval_every and batch_size must be positive")
    curves, chosen, stale = [], 0, 0
    best_state = copy.deepcopy(model.state_dict())
    def objective(p, truth):
        m = metric(truth, p)
        return (m["wmape_iron"]*model.weights[0]+m["wmape_time"]*model.weights[1])/model.weights.sum()
    if not refit:
        initial, energy = model.predict_with_steps(qx, qparent, diagnostics=True)
        best = objective(initial, selection_y)
        curves.append({"epoch": 0, "selection": metric(selection_y, initial), "selection_objective": best,
                       "energy_trajectory": energy, "candidate": "train-only location or legal parent initialization"})
    for epoch in range(1, limit+1):
        callback()
        model.network.train()
        order = torch.randperm(len(x), generator=generator)
        totals = {"loss": 0., "physical_task": 0., "compatibility": 0., "reconstruction": 0.}
        for start in range(0, len(x), batch):
            ix = order[start:start+batch]
            px = None if tp is None else tp[ix]
            optimizer.zero_grad()
            inferred = model.network(tx[ix])
            prediction = model._physical_tensor(inferred, px)
            physical = ((prediction-ty[ix]).abs()/denominator*weights).sum(1).mean()
            direct, group, terms = model.network.supervised_terms(tx[ix], tt[ix])
            direct_physical = ((model._physical_tensor(direct, px)-ty[ix]).abs()/denominator*weights).sum(1).mean()
            group_physical = torch.stack([
                ((model._physical_tensor(group[:, j], px)-ty[ix]).abs()/denominator*weights).sum(1).mean()
                for j in range(group.shape[1])]).mean()
            compatibility = terms["target_compatibility"].mean()
            reconstruction = terms["target_conditioned_reconstruction"].mean()
            loss = (physical + float(config.get("direct_loss_weight", .25))*direct_physical
                    + float(config.get("group_loss_weight", .1))*group_physical
                    + float(config.get("compatibility_loss_weight", .001))*compatibility
                    + float(config.get("reconstruction_loss_weight", .001))*reconstruction)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite joint-PC loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.network.parameters(), 5.)
            optimizer.step()
            for key, value in (("loss", loss), ("physical_task", physical), ("compatibility", compatibility), ("reconstruction", reconstruction)):
                totals[key] += float(value.detach())*len(ix)/len(x)
        if epoch % interval == 0 or epoch == limit:
            row = {"epoch": epoch, "train_objective": totals, "train": metric(y, model.predict(x, parent))}
            if not refit:
                pred, energy = model.predict_with_steps(qx, qparent, diagnostics=True)
                value = objective(pred, selection_y)
                row.update(selection=metric(selection_y, pred), selection_objective=value, energy_trajectory=energy)
                if value < best-1e-10:
                    best, chosen, stale = value, epoch, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    stale += interval
            else:
                row["stage"] = "fixed_epoch_refit_without_query_labels"
            curves.append(row)
            if not refit and epoch >= int(config.get("min_epochs", 20)) and stale >= patience:
                break
    if not refit:
        model.network.load_state_dict(best_state)
    else:
        chosen = limit
    settings = {"epochs": chosen, "target_steps": model.network.steps, "origin": model.origin}
    return {"model": model, "prediction": model.predict(qx, qparent), "train_prediction": model.predict(x, parent),
            "curves": curves, "selected_settings": settings, "selected_iterations": chosen}
