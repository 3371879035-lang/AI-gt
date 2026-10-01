"""Fold-local teacher force supervision for a joint target/latent energy.

Unlike B006 output distillation/anchor, energy training observes derivatives
of E(x,z,t) at candidate targets around the honest OOF teacher. No synthetic
input rows, external weights, chronology, or query labels are used. Candidate
target perturbations are optimization probes, not extra labeled observations.
The caller supplies audited canonical teacher predictions at real input rows.
"""
from __future__ import annotations
import copy
import importlib.util
from pathlib import Path
import numpy as np
import torch
from torch import nn

try:
    from . import joint_pc as joint
except ImportError:
    spec = importlib.util.spec_from_file_location("_teacher_joint_pc", Path(__file__).with_name("joint_pc.py"))
    joint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(joint)

metric = joint.metric


class TeacherEnergyNetwork(joint.JointEnergyNetwork):
    def __init__(self, config, n_features):
        super().__init__(config, n_features)
        # Candidate-target-dependent SPD precision permits cross-target forces.
        # Bounds prevent unconstrained curvature from exploding inverse updates.
        self.precision_head = nn.Sequential(nn.Linear(self.dim+2, self.dim), nn.SiLU(), nn.Linear(self.dim, 3))
        nn.init.zeros_(self.precision_head[-1].weight)
        nn.init.zeros_(self.precision_head[-1].bias)

    def energy_components(self, x, z, target, anchor):
        terms = super().energy_components(x, z, target, anchor)
        raw = self.precision_head(torch.cat([z.mean(1), target], 1))
        a, b = .5+torch.sigmoid(raw[:, 0]), .5+torch.sigmoid(raw[:, 2])
        c = .25*torch.tanh(raw[:, 1])
        residual = target[:, None, :]-self.target_estimates(x,z)
        u = a[:, None]*residual[:, :, 0]
        v = c[:, None]*residual[:, :, 0]+b[:, None]*residual[:, :, 1]
        terms["target_compatibility"] = .25*(u.square()+v.square()).mean(1)
        return terms

    def teacher_force_loss(self, x, teacher, generator, perturbation=.5):
        """Match partial dE/dt holding z fixed, with second-order parameter grads.

        An isotropic teacher-centered quadratic has force (t-teacher)/2.
        Both positive teacher locations and perturbed target states are probed.
        Target nodes are independent of z; no erroneous total dE/dz is used.
        """
        with torch.enable_grad():
            anchor = self.encode(x)
            z = anchor.clone()
            noise = torch.randn(teacher.shape, generator=generator, dtype=teacher.dtype)*perturbation
            target = (teacher+noise).detach().requires_grad_(True)
            positive = teacher.detach().clone().requires_grad_(True)
            force = torch.autograd.grad(self.energy(x, z, target, anchor).sum(), target, create_graph=True)[0]
            positive_force = torch.autograd.grad(self.energy(x, z, positive, anchor).sum(), positive, create_graph=True)[0]
            return (force-noise*.5).square().mean()+positive_force.square().mean()


class TeacherEnergyCoding(joint.JointPredictiveCoding):
    def __init__(self, config, names, seed):
        if config.get("origin", "independent") != "independent" or config.get("parent_context", False):
            raise ValueError("Teacher energy is an independent full-target function, without parent input context")
        super().__init__(config, names, seed)
        self.teacher_mode = config.get("teacher_mode", "force")
        if self.teacher_mode not in ("force", "distill"):
            raise ValueError("teacher_mode must be force or distill")

    def initialize(self, x, y, parent=None):
        target = super().initialize(x, y, parent)
        self.network = TeacherEnergyNetwork(self.config, len(self.feature_mean))
        return target

    def teacher_coordinates(self, parent, n):
        parent = np.asarray(parent, float)
        if parent.shape != (n, 2) or not np.isfinite(parent).all() or (parent <= 0).any():
            raise ValueError("Positive audited canonical OOF teacher predictions required")
        return ((np.log(parent)-self.target_location)/self.target_scale).astype(np.float32)

    def transform_manifest(self):
        manifest = super().transform_manifest()
        manifest.update(model_class="TeacherEnergyCoding", teacher_mode=self.teacher_mode,
            objective="teacher-centered energy force matching, then physical WMAPE through joint inverse updates",
            teacher_boundary="caller-audited canonical train OOF and fitted-train query teacher; real input rows only",
            teacher_function_derivatives_used=False,
            candidate_perturbation="standardized candidate targets only; no input augmentation or extra labeled observations",
            phase_settings=getattr(self, "phase_settings", {}),
            distinction_from_B006="partial energy-force supervision and target-dependent cross-target SPD curvature; no output anchor in refinement",
            parent_provenance="not inferred by this module; caller must audit nested OOF lineage",
            improvement_claim=False)
        return manifest

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        m = saved["manifest"]
        if m.get("model_class") != "TeacherEnergyCoding":
            raise ValueError("TeacherEnergyCoding checkpoint required")
        obj = cls(m["config"], m["names"], m["seed"])
        for key in ("feature_mean", "feature_scale", "target_location", "target_scale", "train_mean_y", "log_lower", "log_upper"):
            setattr(obj, key, np.asarray(m[key], float))
        obj.phase_settings = m.get("phase_settings", {})
        obj.network = TeacherEnergyNetwork(obj.config, len(obj.feature_mean))
        obj.network.load_state_dict(saved["network"])
        obj.network.eval()
        return obj


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None,
                model_class=TeacherEnergyCoding):
    refit = selected_settings is not None
    if not refit and selection_y is None:
        raise ValueError("Inner selection labels required unless phase epochs are frozen")
    model = model_class(config, names, seed)
    model.initialize(x, y, parent)
    tx = torch.from_numpy(model.transform(x, parent))
    ty = torch.tensor(np.asarray(y), dtype=torch.float32)
    teacher = torch.from_numpy(model.teacher_coordinates(parent, len(x)))
    # qparent is validated in refit too, but only selection consumes its values.
    query_teacher = model.teacher_coordinates(qparent, len(qx))
    weights = torch.tensor(model.weights/model.weights.sum(), dtype=torch.float32)
    denominator = torch.tensor(model.train_mean_y, dtype=torch.float32)
    interval, batch = int(config.get("eval_every", 5)), int(config.get("batch_size", 128))
    perturbation = float(config.get("candidate_perturbation", .5))
    if interval <= 0 or batch <= 0 or not np.isfinite(perturbation) or perturbation <= 0:
        raise ValueError("Positive batch, interval, and candidate perturbation required")
    recipe = {"target_steps": model.network.steps, "origin": model.origin, "teacher_mode": model.teacher_mode}
    if refit:
        for key, value in recipe.items():
            if key in selected_settings and selected_settings[key] != value:
                raise ValueError(f"Refit recipe mismatch: {key}")
        if any(k not in selected_settings for k in ("distill_epochs", "energy_epochs", "epochs")):
            raise ValueError("Freeze distill_epochs, energy_epochs and physical epochs explicitly")
    curves, chosen = [], {}

    def physical(coordinate, truth):
        return ((model._physical_tensor(coordinate)-truth).abs()/denominator*weights).sum(1).mean()

    def distill_loss(bx, bt):
        z = model.network.encode(bx)
        direct = model.network.initial_target(bx,z)
        groups = model.network.target_estimates(bx,z)
        return ((direct-bt).square()*weights).sum(1).mean()+.25*((groups-bt[:, None]).square()*weights).sum(2).mean()

    def selection_value(phase):
        if phase == "distill":
            p = model.predict_with_steps(qx, qparent, steps=0)
        else:
            p = model.predict(qx, qparent)
        if phase != "physical":
            coordinate = (np.log(p)-model.target_location)/model.target_scale
            return float(((coordinate-query_teacher)**2*weights.numpy()).sum(1).mean())
        m = metric(selection_y, p)
        return float(np.dot([m["wmape_iron"], m["wmape_time"]], weights.numpy()))

    phases = (("distill", "distill_epochs", "max_distill_epochs", 100),
              ("energy", "energy_epochs", "max_energy_epochs", 80),
              ("physical", "epochs", "max_epochs", 60))
    for phase_index, (phase, key, maxkey, default) in enumerate(phases):
        limit = int(selected_settings[key] if refit else config.get(maxkey, default))
        if phase == "energy" and model.teacher_mode == "distill":
            if refit and limit != 0:
                raise ValueError("Ordinary distillation control cannot contain energy training")
            limit = 0
        if limit < 0:
            raise ValueError("Phase epochs must be nonnegative")
        # Independent RNG/optimizer per phase makes selected-epoch outer replay
        # independent of discarded extra selection epochs in earlier phases.
        generator = torch.Generator().manual_seed(int(seed)+97+phase_index*1000)
        # Restricted physical adaptation changes the learning mechanism while
        # preserving every unselected parameter. All requires_grad flags stay
        # on because inverse-state derivatives still need the frozen function.
        # Clear every gradient each batch; only selected parameters are updated.
        scope = config.get("physical_parameter_scope", "all") if phase == "physical" else "all"
        if scope not in ("all", "readout", "target_heads"):
            raise ValueError("Unknown physical parameter scope")
        if scope == "all":
            trainable = list(model.network.parameters())
        else:
            prefixes = ("initial_head.",)
            if scope == "target_heads":prefixes += ("shared_target.", "group_target_heads.")
            trainable = [p for name,p in model.network.named_parameters() if name.startswith(prefixes)]
        if not trainable:raise ValueError("Physical adaptation selected no parameters")
        if refit and "physical_parameter_scope" in selected_settings:
            if selected_settings["physical_parameter_scope"] != config.get("physical_parameter_scope", "all"):
                raise ValueError("Frozen physical parameter scope mismatch")
        optimizer = torch.optim.AdamW(trainable, lr=float(config.get("lr", .002)),
                                      weight_decay=float(config.get("weight_decay", .01)))
        best_state = copy.deepcopy(model.state_dict())
        best_epoch, stale = 0, 0
        best = selection_value(phase) if not refit else None
        if not refit:
            curves.append({"phase": phase, "epoch": 0, "selection_objective": best,
                           "selection_source": "inner labels" if phase == "physical" else "fitted-inner-train canonical teacher"})
        for epoch in range(1, limit+1):
            callback()
            model.network.train()
            order = torch.randperm(len(x), generator=generator)
            totals = {"loss": 0., "force": 0., "physical": 0.}
            for start in range(0, len(x), batch):
                ix = order[start:start+batch]
                bx, bt = tx[ix], teacher[ix]
                model.network.zero_grad(set_to_none=True)
                zero = bx.new_zeros(())
                force, task = zero, zero
                if phase == "distill":
                    loss = distill_loss(bx, bt)
                elif phase == "energy":
                    force = model.network.teacher_force_loss(bx, bt, generator, perturbation)
                    z = model.network.encode(bx)
                    reconstruction = model.network.energy_components(bx, z, bt, z)["target_conditioned_reconstruction"].mean()
                    loss = force+.1*distill_loss(bx, bt)+.001*reconstruction
                else:
                    task = physical(model.network(bx), ty[ix])
                    z = model.network.encode(bx)
                    direct = model.network.initial_target(bx,z)
                    loss = task+float(config.get("direct_loss_weight", .25))*physical(direct, ty[ix])
                    retention = float(config.get("force_retention_weight", .01)) if model.teacher_mode == "force" else 0.
                    if retention:
                        force = model.network.teacher_force_loss(bx, bt, generator, perturbation)
                        loss = loss+retention*force
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite teacher-energy objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 5.)
                optimizer.step()
                for name, value in (("loss", loss), ("force", force), ("physical", task)):
                    totals[name] += float(value.detach())*len(ix)/len(x)
            if epoch % interval == 0 or epoch == limit:
                row = {"phase": phase, "epoch": epoch, "train_objective": totals,
                       "parameter_scope": scope,
                       "optimized_parameter_count": sum(p.numel() for p in trainable),
                       "train": metric(y, model.predict(x, parent))}
                if refit:
                    row["stage"] = "fixed_phase_epochs_no_query_labels"
                else:
                    value = selection_value(phase)
                    row["selection_objective"] = value
                    row["selection_source"] = "inner labels" if phase == "physical" else "fitted-inner-train canonical teacher"
                    if value < best-1e-10:
                        best, best_epoch, stale = value, epoch, 0
                        best_state = copy.deepcopy(model.state_dict())
                    else:
                        stale += interval
                curves.append(row)
                if not refit and epoch >= int(config.get("min_epochs", 10)) and stale >= int(config.get("patience", 25)):
                    break
        if refit:
            chosen[key] = limit
        else:
            model.network.load_state_dict(best_state)
            chosen[key] = best_epoch
    settings = dict(recipe, **chosen)
    if "physical_parameter_scope" in config:
        settings["physical_parameter_scope"] = config["physical_parameter_scope"]
    model.phase_settings = settings
    return {"model": model, "prediction": model.predict(qx, qparent), "train_prediction": model.predict(x, parent),
            "curves": curves, "selected_settings": settings,
            "selected_iterations": sum(chosen.values())}
