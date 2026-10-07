"""Line C: median regression with optional noncrossing quantile supervision.

Only inner-training labels select the epoch. The chosen epoch is replayed from
fresh initialization on the full supplied training set. Outer evaluation inputs
are used solely for final inference; this module never accepts their labels.
"""
from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


DEFAULTS = {
    "family": "distribution_neural", "mode": "median_mae",
    "target_scope": "time", "width": 32, "depth": 2,
    "epochs": 240, "min_epochs": 60, "patience": 40, "eval_every": 5,
    "inner_fraction": .2, "learning_rate": .001, "weight_decay": .01,
    "batch_size": 128, "aux_weight": .2, "quantiles": [.1, .5, .9], "mixup_alpha": 0.0, "input_noise": 0.0, "ema_decay": 0.0,
    "backbone": "mlp", "input_features": None, "pair_names": None,
    "interaction_kind": "product",
}


def validate_recipe(recipe):
    if not isinstance(recipe, Mapping):
        raise TypeError("recipe must be a mapping")
    unknown = set(recipe) - set(DEFAULTS)
    if unknown:
        raise ValueError("Unknown recipe fields: " + ", ".join(sorted(unknown)))
    p = {**DEFAULTS, **dict(recipe)}
    if p["family"] != "distribution_neural":
        raise ValueError("family must be distribution_neural")
    if p["mode"] not in ("median_mae", "auxiliary_quantiles"):
        raise ValueError("Unknown distribution mode")
    if p["target_scope"] not in ("iron", "time", "both"):
        raise ValueError("Unknown target_scope")
    for name in ("width", "depth", "epochs", "min_epochs", "patience", "eval_every", "batch_size"):
        v = p[name]
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(name + " must be a positive integer")
        p[name] = int(v)
    if p["min_epochs"] > p["epochs"]:
        raise ValueError("min_epochs must not exceed epochs")
    for name in ("inner_fraction", "learning_rate", "weight_decay", "aux_weight"):
        v = p[name]
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number)) or not np.isfinite(v):
            raise ValueError(name + " must be finite numeric")
        p[name] = float(v)
    if not 0 < p["inner_fraction"] < .5 or p["learning_rate"] <= 0:
        raise ValueError("Invalid inner fraction or learning rate")
    if p["weight_decay"] < 0 or p["aux_weight"] < 0:
        raise ValueError("Negative regularization or auxiliary weight")
    if p["mode"] == "auxiliary_quantiles" and p["aux_weight"] <= 0:
        raise ValueError("Auxiliary mode needs a positive auxiliary weight")
    if not isinstance(p["quantiles"], (list, tuple)) or len(p["quantiles"]) != 3 or not (0 < p["quantiles"][0] < p["quantiles"][1] < p["quantiles"][2] < 1):
        raise ValueError("quantiles must be three increasing values in (0,1)")
    p["quantiles"] = [float(q) for q in p["quantiles"]]
    if p['backbone'] not in ('mlp', 'additive'):
        raise ValueError('Unknown backbone')
    if p['input_features'] is not None:
        v=p['input_features']
        if not isinstance(v,list) or not v or any(not isinstance(n,str) for n in v) or len(set(v))!=len(v):
            raise ValueError('Expected unique feature names')
    if p['pair_names'] is not None:
        pairs=p['pair_names']
        if p['backbone']!='additive' or not isinstance(pairs,list) or not p['input_features']:
            raise ValueError('Named pairs require additive backbone and explicit input_features')
        if any(not isinstance(v,list) or len(v)!=2 or v[0]==v[1] or any(n not in p['input_features'] for n in v) for v in pairs):
            raise ValueError('Invalid pair features')
        if len(set(tuple(sorted(v)) for v in pairs))!=len(pairs):
            raise ValueError('Duplicate pairs')
    if p['interaction_kind'] not in ('product','bivariate','pair_attention','product_augmented'):
        raise ValueError('Unknown interaction_kind')
    if p['interaction_kind'] != 'product' and (p['backbone']!='additive' or not p['pair_names']):
        raise ValueError('Learnable interactions require declared additive pairs')
    return p


def _hash_arrays(*arrays):
    h = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(str((a.dtype.str, a.shape)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def _model(x_width, y, cols, p, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    active_y = y[:, cols]
    log_center = np.log(np.median(active_y, axis=0))
    q = np.quantile(active_y, [.1, .5, .9], axis=0)
    gaps = np.maximum(np.stack([np.log(q[1] / q[0]), np.log(q[2] / q[1])]), 1e-4)
    gap_bias = np.log(np.expm1(gaps))

    pairs=[(p['input_features'].index(a),p['input_features'].index(b)) for a,b in (p['pair_names'] or [])]
    channels=x_width+len(pairs)

    class AdditiveBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            w=p['width']
            self.input_weight=nn.Parameter(torch.randn(channels,w)*.15)
            self.input_bias=nn.Parameter(torch.zeros(channels,w))
            self.weights=nn.ParameterList([nn.Parameter(torch.randn(channels,w,w)/np.sqrt(w)) for _ in range(p['depth']-1)])
            self.biases=nn.ParameterList([nn.Parameter(torch.zeros(channels,w)) for _ in range(p['depth']-1)])
            # Construct extra interaction modules AFTER the shared backbone so
            # all main-effect weights have identical initialization across modes.
            if p['interaction_kind'] != 'product':
                self.pair_weight=nn.Parameter(torch.randn(len(pairs),2,w)*.15)
                self.pair_bias=nn.Parameter(torch.zeros(len(pairs),w))
            if p['interaction_kind']=='product_augmented':
                # Exact original product initialization plus zero-initialized
                # trainable coordinate weights. No pretraining/eval dependency.
                self.coordinate_weight=nn.Parameter(torch.zeros(len(pairs),2,w))
            if p['interaction_kind']=='pair_attention':
                self.pair_scores=nn.Parameter(torch.zeros(len(pairs),2,w))
                self.pair_values=nn.Parameter(torch.randn(len(pairs),2,w,w)/np.sqrt(w))
        def forward(self,x):
            a=torch.cat([x]+[(x[:,i]*x[:,j])[:,None] for i,j in pairs],dim=1) if pairs else x
            h=torch.nn.functional.gelu(a[:,:,None]*self.input_weight+self.input_bias)
            if p['interaction_kind'] != 'product':
                pair_x=torch.stack([x[:,[i,j]] for i,j in pairs],dim=1)
                if p['interaction_kind']=='product_augmented':
                    products=torch.stack([x[:,i]*x[:,j] for i,j in pairs],dim=1)
                    ph=torch.nn.functional.gelu(products[:,:,None]*self.input_weight[x_width:]+self.input_bias[x_width:]+torch.einsum('bpi,piw->bpw',pair_x,self.coordinate_weight))
                elif p['interaction_kind']=='bivariate':
                    ph=torch.nn.functional.gelu(torch.einsum('bpi,piw->bpw',pair_x,self.pair_weight)+self.pair_bias)
                else:
                    tokens=torch.nn.functional.gelu(pair_x[:,:,:,None]*self.pair_weight[None]+self.pair_bias[None,:,None,:])
                    scores=torch.einsum('bpiw,piw->bpi',tokens,self.pair_scores)/np.sqrt(p['width'])
                    values=torch.einsum('bpiw,piwv->bpiv',tokens,self.pair_values)
                    ph=(torch.softmax(scores,dim=2)[:,:,:,None]*values).sum(dim=2)
                h=torch.cat([h[:,:x_width],ph],dim=1)
            for w,b in zip(self.weights,self.biases):
                h=torch.nn.functional.gelu(torch.einsum('bfh,fhk->bfk',h,w)+b)
            return h

    class AdditiveHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=nn.Parameter(torch.zeros(channels,p['width'],len(cols)))
            self.bias=nn.Parameter(torch.zeros(len(cols)))
        def forward(self,h):
            return torch.einsum('bfh,fho->bo',h,self.weight)/np.sqrt(channels)+self.bias

    class DistributionNet(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            previous = x_width
            for _ in range(p["depth"]):
                layers += [nn.Linear(previous, p["width"]), nn.GELU()]
                previous = p["width"]
            self.backbone = AdditiveBackbone() if p['backbone']=='additive' else nn.Sequential(*layers)
            self.median_head = AdditiveHead() if p['backbone']=='additive' else nn.Linear(previous, len(cols))
            nn.init.zeros_(self.median_head.weight)
            nn.init.zeros_(self.median_head.bias)
            self.register_buffer("log_center", torch.tensor(log_center, dtype=torch.float32))
            # These extra heads are deliberately initialized after the identical
            # backbone and median head. They add parameters, not extra examples.
            self.auxiliary = p["mode"] == "auxiliary_quantiles"
            if self.auxiliary:
                self.lower_gap_head = AdditiveHead() if p['backbone']=='additive' else nn.Linear(previous, len(cols))
                self.upper_gap_head = AdditiveHead() if p['backbone']=='additive' else nn.Linear(previous, len(cols))
                for j, head in enumerate((self.lower_gap_head, self.upper_gap_head)):
                    nn.init.zeros_(head.weight)
                    with torch.no_grad():
                        head.bias.copy_(torch.tensor(gap_bias[j], dtype=torch.float32))

        def forward(self, x):
            h = self.backbone(x)
            log_median = self.log_center + self.median_head(h)
            if not self.auxiliary:
                return torch.exp(torch.clamp(log_median, -25., 25.))
            lower = log_median - torch.nn.functional.softplus(self.lower_gap_head(h))
            upper = log_median + torch.nn.functional.softplus(self.upper_gap_head(h))
            # A shared monotone bound preserves order and positive outputs.
            return torch.exp(torch.clamp(torch.stack([lower, log_median, upper], dim=-1), -25., 25.))

    return DistributionNet()


def _stage(x, y, cols, p, seed, *, stop_x=None, stop_y=None, epochs=None, state_capture=None):
    import torch

    center = x.mean(0)
    scale = x.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    loss_scale = y[:, cols].mean(0)
    tx = torch.tensor((x - center) / scale, dtype=torch.float32)
    ty = torch.tensor(y[:, cols], dtype=torch.float32)
    ls = torch.tensor(loss_scale, dtype=torch.float32)
    model = _model(x.shape[1], y, cols, p, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"])
    auxiliary = p["mode"] == "auxiliary_quantiles"
    qlevels = torch.tensor([p["quantiles"][0], p["quantiles"][2]], dtype=torch.float32)

    def loss_for(output, target):
        median = output[:, :, 1] if auxiliary else output
        median_loss = torch.mean(torch.abs(median - target) / ls)
        if not auxiliary:
            return median_loss
        residual = (target[:, :, None] - output[:, :, [0, 2]]) / ls[None, :, None]
        pinball = torch.maximum(qlevels * residual, (qlevels - 1.) * residual).mean()
        return median_loss + p["aux_weight"] * 2. * pinball

    def infer(values):
        a = torch.tensor((values - center) / scale, dtype=torch.float32)
        model.eval()
        with torch.no_grad():
            return np.concatenate([model(a[j:j + p["batch_size"]]).numpy()
                                   for j in range(0, len(a), p["batch_size"])])

    curve = []

    def measure(epoch):
        train_output = infer(x)
        train_median = train_output[:, :, 1] if auxiliary else train_output
        train_mae = (np.abs(train_median - y[:, cols]) / loss_scale).mean(0)
        row = {"epoch": epoch, "train_normalized_mae": float(train_mae.mean()),
               "train_target_normalized_mae": train_mae.tolist()}
        if stop_y is not None:
            stop_output = infer(stop_x)
            stop_median = stop_output[:, :, 1] if auxiliary else stop_output
            stop_mae = (np.abs(stop_median - stop_y[:, cols]) / loss_scale).mean(0)
            row.update(inner_stop_normalized_mae=float(stop_mae.mean()),
                       inner_stop_target_normalized_mae=stop_mae.tolist())
        curve.append(row)
        return row

    ema_state = None
    first = measure(0)
    best_epoch = 0
    best_loss = first.get("inner_stop_normalized_mae", math.inf)
    last_improvement = 0
    actual_epochs = 0
    rng = np.random.default_rng(seed)
    maximum = p["epochs"] if epochs is None else int(epochs)
    for epoch in range(1, maximum + 1):
        model.train()
        order = rng.permutation(len(x))
        for start in range(0, len(x), p["batch_size"]):
            ids = order[start:start + p["batch_size"]]
            bx = tx[ids]; by = ty[ids]
            alpha = float(p.get("mixup_alpha", 0.0))
            if alpha > 0 and len(ids) > 1:
                lam = float(rng.beta(alpha, alpha))
                perm = rng.permutation(len(ids))
                bx = lam * bx + (1.0 - lam) * tx[ids[perm]]
                by = lam * by + (1.0 - lam) * ty[ids[perm]]
            noise = float(p.get("input_noise", 0.0))
            if noise > 0:
                bx = bx + torch.tensor(rng.normal(0.0, noise, size=tuple(bx.shape)), dtype=torch.float32)
            loss = loss_for(model(bx), by)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite distribution training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            decay = float(p.get("ema_decay", 0.0))
            if decay > 0:
                with torch.no_grad():
                    if ema_state is None:
                        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items():
                            if v.dtype.is_floating_point:
                                ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
                            else:
                                ema_state[k] = v.detach().clone()
        actual_epochs = epoch
        if epoch % p["eval_every"] == 0 or epoch == maximum:
            row = measure(epoch)
            if stop_y is not None:
                value = row["inner_stop_normalized_mae"]
                if value < best_loss - 1e-10:
                    best_loss, best_epoch, last_improvement = value, epoch, epoch
                if epoch >= p["min_epochs"] and epoch - last_improvement >= p["patience"]:
                    break
    if ema_state is not None:
        model.load_state_dict(ema_state)
    state_hash = hashlib.sha256()
    for name, value in model.state_dict().items():
        state_hash.update(name.encode("utf-8"))
        state_hash.update(value.detach().cpu().numpy().tobytes())
    count = lambda part: sum(v.numel() for v in part.parameters())
    meta = {
        "actual_epochs": actual_epochs, "selected_epochs": best_epoch if stop_y is not None else actual_epochs,
        "curve": curve, "train_rows": len(x), "preprocessing_mean": center.tolist(),
        "preprocessing_scale": scale.tolist(), "loss_scale": loss_scale.tolist(),
        "trainable_parameters": count(model), "backbone_parameters": count(model.backbone),
        "median_head_parameters": count(model.median_head),
        "auxiliary_head_parameters": count(model.lower_gap_head) + count(model.upper_gap_head) if auxiliary else 0,
        "fitted_state_sha256": state_hash.hexdigest(),
        "optimization_steps": actual_epochs * int(np.ceil(len(x) / p["batch_size"])),
        "training_data_sha256": _hash_arrays(x, y),
    }
    if stop_y is not None:
        meta["best_inner_stop_normalized_mae"] = best_loss
    if state_capture is not None:
        # Capture after the final EMA state was installed. This branch does not
        # run in the historical prediction-only path or change training RNG.
        state_capture.update(
            state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            center=torch.tensor(center.copy(), dtype=torch.float64),
            scale=torch.tensor(scale.copy(), dtype=torch.float64),
        )
    return infer, meta


def fit_predict(recipe, X_train, y_train, X_eval, seed=260927, feature_names=None,
                *, model_out=None, training_artifact=None):
    """Return positive Nx2 predictions and metadata with ndarray diagnostics.

    Inactive targets are training medians solely to keep the shape valid. The
    caller MUST replace their columns with its frozen champion predictions.
    Quantile arrays, when present, have shape N x 2 x 3; inactive target columns
    are NaN and must never be deployed. Optional model_out saves the final refit.
    """
    import torch

    started = time.perf_counter()
    p = validate_recipe(recipe)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    x, y, xe = [np.asarray(a, dtype=np.float64) for a in (X_train, y_train, X_eval)]
    if x.ndim != 2 or xe.ndim != 2 or not x.shape[1] or xe.shape[1] != x.shape[1] or y.shape != (len(x), 2):
        raise ValueError("Expected matching feature matrices and Nx2 training targets")
    if len(x) < 30 or len(xe) < 1:
        raise ValueError("Need at least 30 training rows and one evaluation row")
    if not all(np.isfinite(a).all() for a in (x, y, xe)) or (y <= 0).any():
        raise ValueError("Finite features and positive finite training targets required")
    if feature_names is not None and (len(feature_names) != x.shape[1] or len(set(feature_names)) != len(feature_names)):
        raise ValueError("feature_names must be unique and match input width")
    if p['input_features'] is not None:
        if feature_names is None or any(n not in feature_names for n in p['input_features']):
            raise ValueError('Selected feature missing from supplied names')
        ids=[list(feature_names).index(n) for n in p['input_features']]
        x,xe=x[:,ids],xe[:,ids]
    cols = {"iron": [0], "time": [1], "both": [0, 1]}[p["target_scope"]]
    order = np.random.default_rng(seed).permutation(len(x))
    n_stop = max(1, int(math.ceil(len(x) * p["inner_fraction"])))
    stop_ids, train_ids = order[:n_stop], order[n_stop:]
    torch.set_num_threads(1)
    captured = {} if model_out is not None else None
    with threadpool_limits(limits=1):
        _, inner = _stage(x[train_ids], y[train_ids], cols, p, seed,
                          stop_x=x[stop_ids], stop_y=y[stop_ids])
        infer, final = _stage(x, y, cols, p, seed, epochs=inner["selected_epochs"],
                              state_capture=captured)
        eval_out, train_out = infer(xe), infer(x)
    auxiliary = p["mode"] == "auxiliary_quantiles"
    eval_median = eval_out[:, :, 1] if auxiliary else eval_out
    train_median = train_out[:, :, 1] if auxiliary else train_out
    prediction = np.tile(np.median(y, 0), (len(xe), 1))
    train_prediction = np.tile(np.median(y, 0), (len(x), 1))
    prediction[:, cols] = eval_median
    train_prediction[:, cols] = train_median
    if not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise FloatingPointError("Invalid final prediction")
    final.update({
        "recipe": p, "seed": seed, "family": p["family"], "target_scope": p["target_scope"],
        "network_feature_names": p['input_features'] or feature_names,
        "structural_change": "Declared pair channels: "+p["interaction_kind"]+"; univariate main effects unchanged",
        "active_target_indices": cols, "train_predictions": train_prediction,
        "inner": inner, "inner_train_indices": train_ids.tolist(), "inner_stop_indices": stop_ids.tolist(),
        "inner_indices_sha256": _hash_arrays(train_ids, stop_ids), "fit_count": 2,
        "evaluation_rows": len(xe), "feature_names": None if feature_names is None else list(feature_names),
        "evaluation_labels_used": False, "evaluation_features_used_for_fitting": False,
        "early_stopping": "inner median normalized MAE; fresh full-training refit at the selected epoch",
        "minimum_inner_training_epochs": p["min_epochs"],
        "zero_epoch_selection_allowed": True,
        "loss": "raw_target_normalized_MAE" + (" + auxiliary normalized pinball tails" if auxiliary else ""),
        "prediction_coordinate": "exp of log predictions bounded to [-25,25] for numerical stability",
        "inactive_parameters": [] if auxiliary else ["aux_weight", "quantiles"],
        "inactive_target_policy": "Shape placeholders only; runner must preserve champion columns",
        "scope_limit": "Fitted training predictions are not out-of-fold generalization estimates",
        "model_weights_saved": False, "runtime_seconds": time.perf_counter() - started,
    })
    if auxiliary:
        eq = np.full((len(xe), 2, 3), np.nan)
        tq = np.full((len(x), 2, 3), np.nan)
        eq[:, cols, :] = eval_out
        tq[:, cols, :] = train_out
        final.update(eval_quantiles=eq, train_quantiles=tq, quantile_levels=[float(q) for q in p["quantiles"]],
                     quantile_ordering="positive logmedian minus/plus softplus gaps; noncrossing by construction")
    if model_out is not None:
        path = Path(model_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        excluded = {"train_predictions", "eval_quantiles", "train_quantiles",
                    "runtime_seconds", "model_path", "model_sha256"}
        checkpoint = {
            "format": "aic_time_distribution_state_v1", "format_version": 1,
            **captured, "recipe": p, "seed": seed, "active_target_indices": cols,
            "input_feature_names": None if feature_names is None else list(feature_names),
            "network_feature_names": list(p['input_features'] or feature_names or []),
            "network_input_width": int(x.shape[1]),
            "selected_epochs": int(final["selected_epochs"]),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "training_artifact": _safe_value(training_artifact or {}),
            "training_metadata": _safe_value({**{k: v for k, v in final.items() if k not in excluded},
                                               "model_weights_saved": True}),
            "inactive_target_policy": "Only active target columns may be used; inactive placeholders are not exported.",
            "inference": {"normalization": "numpy float64 before torch float32 conversion",
                          "batch_size": p["batch_size"], "auxiliary_median_index": 1,
                          "evaluation_labels_used": False, "model_parameters_frozen": True},
        }
        tmp = path.with_name(path.name + ".tmp")
        torch.save(checkpoint, tmp)
        tmp.replace(path)
        final.update(model_weights_saved=True, model_path=str(path),
                     model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return prediction, final


def _safe_value(value):
    """Restrict checkpoint metadata to tensors and weights_only-safe primitives."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value)).clone()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_value(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Unsafe checkpoint metadata type: " + type(value).__name__)


def load_checkpoint(path):
    """Load a frozen state without unpickling local model classes or fitting."""
    import torch
    c = torch.load(Path(path), map_location="cpu", weights_only=True)
    if c.get("format") != "aic_time_distribution_state_v1" or c.get("format_version") != 1:
        raise ValueError("Unsupported time-expert checkpoint")
    if c["source_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Checkpoint inference source hash differs")
    p = validate_recipe(c["recipe"])
    cols = {"iron": [0], "time": [1], "both": [0, 1]}[p["target_scope"]]
    if c["active_target_indices"] != cols:
        raise ValueError("Checkpoint active targets disagree with recipe")
    width = int(c["network_input_width"])
    center, scale = c["center"], c["scale"]
    if center.dtype != torch.float64 or scale.dtype != torch.float64 or tuple(center.shape) != (width,) or tuple(scale.shape) != (width,):
        raise ValueError("Invalid frozen float64 preprocessing")
    if not torch.isfinite(center).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid frozen preprocessing values")
    # Dummy positive values establish only topology. All parameters and label-
    # derived buffers, including log_center, are overwritten by strict loading.
    model = _model(width, np.ones((2, 2), dtype=np.float64), cols, p, int(c["seed"]))
    model.load_state_dict(c["state_dict"], strict=True)
    model.eval()
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode("utf-8")); h.update(value.detach().cpu().numpy().tobytes())
    if h.hexdigest() != c["training_metadata"]["fitted_state_sha256"]:
        raise ValueError("Fitted state hash differs")
    return model, c


def predict_checkpoint(path, X_eval, feature_names=None):
    """Return only active target columns; no train/test labels are accepted."""
    import torch
    model, c = load_checkpoint(path)
    x = np.asarray(X_eval, dtype=np.float64)
    if x.ndim != 2 or len(x) < 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty feature matrix")
    names = c["input_feature_names"]
    if names is not None:
        if feature_names is None or list(feature_names) != names or x.shape[1] != len(names):
            raise ValueError("Input feature order differs from checkpoint")
    network_names = c["network_feature_names"]
    if c["recipe"]["input_features"] is not None:
        if feature_names is None:
            raise ValueError("Selected-feature model requires names")
        x = x[:, [list(feature_names).index(n) for n in network_names]]
    if x.shape[1] != c["network_input_width"]:
        raise ValueError("Network feature width differs")
    center, scale = c["center"].numpy(), c["scale"].numpy()
    # Keep the historical infer conversion and batch layout byte-for-byte.
    a = torch.tensor((x - center) / scale, dtype=torch.float32)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), torch.no_grad():
        out = np.concatenate([model(a[j:j + c["recipe"]["batch_size"]]).numpy()
                              for j in range(0, len(a), c["recipe"]["batch_size"])])
    if c["recipe"]["mode"] == "auxiliary_quantiles":
        out = out[:, :, 1]
    if not np.isfinite(out).all() or (out <= 0).any():
        raise FloatingPointError("Invalid loaded-model prediction")
    return out
