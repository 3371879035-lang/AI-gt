"""Train-only invertible common/contrast coordinates for joint target-latent PC.

This is a representation/energy-geometry hypothesis, not a new denoising model
or evidence of an improvement. It reuses the frozen joint energy network and
its physical WMAPE supervision. An unscaled orthogonal rotation is a control;
the substantive treatment balances the common and contrast factor variances.
Parent legality is the nested-OOF caller's responsibility, never inferred here.
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import numpy as np
import torch

try:
    from . import joint_pc as joint
except ImportError:
    _spec = importlib.util.spec_from_file_location("_factor_frozen_joint_pc", Path(__file__).with_name("joint_pc.py"))
    joint = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(joint)

metric = joint.metric


class FactorPredictiveCoding(joint.JointPredictiveCoding):
    """PC in invertible factors of train-standardized log target coordinates.

    row-vector convention: factor = raw_standardized @ rotation / factor_scale.
    identity + scale_factors=False exactly controls the original representation.
    common_contrast uses (log Iron + log Time)/sqrt(2) and their difference
    after per-target training standardization. No physical rate unit is claimed.
    """
    def __init__(self, config, names, seed):
        super().__init__(config, names, seed)
        self.factor_basis = config.get("factor_basis", "common_contrast")
        if self.factor_basis not in ("identity", "common_contrast", "pca"):
            raise ValueError("factor_basis must be identity, common_contrast or pca")
        self.scale_factors = bool(config.get("scale_factors", True))
        self.factor_scale_floor = float(config.get("factor_scale_floor", .1))
        if not np.isfinite(self.factor_scale_floor) or self.factor_scale_floor <= 0:
            raise ValueError("factor_scale_floor must be finite and positive")

    def initialize(self, x, y, parent=None):
        standardized = super().initialize(x, y, parent).astype(float)
        # super initializes only from the supplied train rows. Query features,
        # labels and parent predictions never enter this fitted geometry.
        self.factor_covariance = np.atleast_2d(np.cov(standardized, rowvar=False, bias=True))
        if not np.isfinite(self.factor_covariance).all():
            raise ValueError("At least two finite training rows required")
        if self.factor_basis == "identity":
            self.factor_rotation = np.eye(2)
        elif self.factor_basis == "common_contrast":
            self.factor_rotation = np.array([[1., 1.], [1., -1.]])/np.sqrt(2.)
        else:
            eigenvalues, vectors = np.linalg.eigh(self.factor_covariance)
            self.factor_rotation = vectors[:, np.argsort(eigenvalues)[::-1]]
            # Fix PCA signs without any selection/query data.
            for j in range(2):
                pivot = np.argmax(np.abs(self.factor_rotation[:, j]))
                if self.factor_rotation[pivot, j] < 0:
                    self.factor_rotation[:, j] *= -1
        rotated = standardized @ self.factor_rotation
        self.factor_empirical_scale = rotated.std(0)
        self.factor_scale = (np.maximum(self.factor_empirical_scale, self.factor_scale_floor)
                             if self.scale_factors else np.ones(2))
        return (rotated/self.factor_scale).astype(np.float32)

    def to_factors(self, y, parent=None):
        """Training/audit conversion only. Prediction never accepts true y."""
        y = np.asarray(y, float)
        if y.ndim != 2 or y.shape[1] != 2 or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError("Positive two-target observations required")
        if self.origin == "parent":
            parent = np.asarray(parent, float)
            if parent.shape != y.shape or not np.isfinite(parent).all() or (parent <= 0).any():
                raise ValueError("Positive corresponding legal parent predictions required")
            raw = np.log(y/parent)
        else:
            raw = np.log(y)
        return ((raw-self.target_location)/self.target_scale) @ self.factor_rotation/self.factor_scale

    def _physical_tensor(self, coordinate, parent=None):
        original = (coordinate*coordinate.new_tensor(self.factor_scale)) @ coordinate.new_tensor(self.factor_rotation.T)
        return super()._physical_tensor(original, parent)

    def transform_manifest(self):
        manifest = super().transform_manifest()
        manifest.update(model_class="FactorPredictiveCoding", factor_basis=self.factor_basis,
            scale_factors=self.scale_factors, factor_scale_floor=self.factor_scale_floor,
            factor_rotation=self.factor_rotation.tolist(), factor_scale=self.factor_scale.tolist(),
            factor_empirical_scale=self.factor_empirical_scale.tolist(),
            factor_covariance=self.factor_covariance.tolist(),
            factor_fit_scope="supplied training rows only; neither selection nor query labels",
            geometry_hypothesis="factor variance balancing changes joint-PC target energy geometry",
            geometry_is_efficacy_evidence=False,
            parent_provenance="provided by caller; requires audited official-training nested OOF")
        return manifest

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        m = saved["manifest"]
        if m.get("model_class") != "FactorPredictiveCoding":
            raise ValueError("FactorPredictiveCoding checkpoint required")
        obj = cls(m["config"], m["names"], m["seed"])
        keys = ("feature_mean", "feature_scale", "target_location", "target_scale", "train_mean_y",
                "log_lower", "log_upper", "factor_rotation", "factor_scale", "factor_empirical_scale", "factor_covariance")
        for key in keys:
            setattr(obj, key, np.asarray(m[key], float))
        cfg = copy.deepcopy(obj.config)
        if obj.use_parent_context and cfg.get("feature_groups") is not None:
            extra = list(range(len(obj.names), len(obj.names)+2))
            if isinstance(cfg["feature_groups"], dict):
                cfg["feature_groups"]["predicted_parent"] = extra
            else:
                cfg["feature_groups"].append(extra)
        obj.network = joint.JointEnergyNetwork(cfg, len(obj.feature_mean))
        obj.network.load_state_dict(saved["network"])
        obj.network.eval()
        return obj


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None):
    """Same API/physical loss as joint_pc; geometry fits training rows only.

    selection_y is exclusively an internal held-out selection label array.
    Fixed-epoch refit consumes no query labels and checks selected geometry.
    The same frozen architecture is trained end-to-end through factor PC steps.
    """
    refit = selected_settings is not None
    if not refit and selection_y is None:
        raise ValueError("Internal selection labels required when settings are not fixed")
    model = FactorPredictiveCoding(config, names, seed)
    target = model.initialize(x, y, parent)
    recipe = {"target_steps": model.network.steps, "origin": model.origin,
              "factor_basis": model.factor_basis, "scale_factors": model.scale_factors,
              "factor_scale_floor": model.factor_scale_floor}
    if refit:
        for key, value in recipe.items():
            if key in selected_settings and selected_settings[key] != value:
                raise ValueError(f"Fixed refit {key} must match internally selected recipe")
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
    def objective(prediction, truth):
        m = metric(truth, prediction)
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
                raise FloatingPointError("Nonfinite factor-PC loss")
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
    settings = {"epochs": chosen, **recipe}
    return {"model": model, "prediction": model.predict(qx, qparent), "train_prediction": model.predict(x, parent),
            "curves": curves, "selected_settings": settings, "selected_iterations": chosen}
