"""Training-neighbor routing consistency sibling of frozen R24 Attention.

Only inner-training labels select the epoch. The chosen epoch is replayed from
fresh initialization on the full supplied training set. Outer evaluation inputs
are used solely for final inference; this module never accepts their labels.

The architecture and output MAE are unchanged. At weight one, a Jensen-Shannon
penalty compares midpoint Attention routing with the detached average routing
of same-spout training neighbors. Output predictions are never regularization
targets. Existing Q/K maps expose routing separately; the original MHA forward
kernel remains untouched. Synthetic midpoints provide an assumption, not labels.
Weight zero leaves the parent's computation and RNG path unchanged.
"""
from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping

import numpy as np
from threadpoolctl import threadpool_limits


DEFAULTS = {
    "family": "distribution_neural", "mode": "median_mae",
    "target_scope": "time", "width": 32, "depth": 2,
    "epochs": 240, "min_epochs": 60, "patience": 40, "eval_every": 5,
    "inner_fraction": .2, "learning_rate": .001, "weight_decay": .01,
    "batch_size": 128, "aux_weight": .2, "quantiles": [.1, .5, .9],
    "backbone": "mlp", "input_features": None, "pair_names": None,
    "interaction_kind": "product", "relation_mode": "scalar", "relation_pair_count": 0,
    "routing_consistency_weight": 0.,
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
    if not isinstance(p["quantiles"], (list, tuple)) or list(p["quantiles"]) != [.1, .5, .9]:
        raise ValueError("This mechanism comparison fixes quantiles to [0.1, 0.5, 0.9]")
    p["quantiles"] = [.1, .5, .9]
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
    if p['relation_mode'] not in ('scalar','vector_sum','vector_attention','global_attention'):
        raise ValueError('Unknown relation mode')
    n=p['relation_pair_count']
    if isinstance(n,bool) or not isinstance(n,int) or n<0:
        raise ValueError('Invalid relation pair count')
    if p['relation_mode'] != 'scalar':
        if p['backbone']!='additive' or p['interaction_kind']!='product_augmented' or not p['pair_names'] or not 1<=n<=len(p['pair_names']):
            raise ValueError('Vector relations need explicit additive augmented pairs')
    elif n:
        raise ValueError('Scalar mode cannot select vector pairs')
    if p['relation_mode']=='global_attention' and n!=3:
        raise ValueError('Global relation routing fixes three relation pairs')
    weight = p['routing_consistency_weight']
    if (isinstance(weight, (bool, np.bool_)) or not isinstance(weight, (int, float, np.number))
            or not np.isfinite(weight) or weight not in (0., 1.)):
        raise ValueError('routing_consistency_weight must be the fixed zero control or one candidate')
    p['routing_consistency_weight'] = float(weight)
    if weight:
        if (p['relation_mode'] != 'vector_attention' or p['mode'] != 'median_mae'
                or p['target_scope']!='time' or p['relation_pair_count']!=3):
            raise ValueError('Routing consistency requires three-token sample Attention, median MAE and Time scope')
        if not p['input_features'] or 'spout_no' not in p['input_features']:
            raise ValueError('Consistency requires explicit spout_no input feature')
    return p


def _hash_arrays(*arrays):
    h = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(str((a.dtype.str, a.shape)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def fit_neighbors(x, spout_index):
    """Fixed same-spout 1-NN fitted solely on the supplied training matrix.

    Distances use every selected feature standardized by this matrix alone.
    Ties choose the first fitting-row index. Singleton spouts receive -1 and
    are excluded from the constraint; they remain in the supervised loss.
    No query or stopping matrix is accepted, and no randomness is consumed.
    """
    x = np.asarray(x, dtype=float)
    if (x.ndim != 2 or len(x) < 1 or not np.isfinite(x).all()
            or isinstance(spout_index, bool) or not isinstance(spout_index, (int, np.integer))
            or not 0 <= spout_index < x.shape[1]):
        raise ValueError('Invalid neighbor fitting matrix or spout index')
    center, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    z = (x - center) / scale
    indices = np.full(len(x), -1, dtype=np.int64)
    for spout in np.unique(x[:, spout_index]):
        rows = np.flatnonzero(x[:, spout_index] == spout)
        if len(rows) < 2:
            continue
        a = z[rows]
        squares = (a * a).sum(1)
        distances = np.maximum(squares[:, None] + squares[None, :] - 2. * (a @ a.T), 0.)
        np.fill_diagonal(distances, np.inf)
        indices[rows] = rows[np.argmin(distances, axis=1)]
    return dict(index=indices, center=center, scale=scale)


def routing_probabilities(attention, tokens):
    """Expose the existing one-head Q/K router without changing MHA forward."""
    import torch
    from torch.nn import functional as F
    width=attention.embed_dim
    if (attention.num_heads!=1 or tokens.ndim!=3 or tokens.shape[1]!=3 or tokens.shape[2]!=width
            or attention.in_proj_weight is None or attention.dropout!=0.):
        raise ValueError('Expected existing one-head three-token zero-dropout Attention')
    bias=attention.in_proj_bias
    query=F.linear(tokens,attention.in_proj_weight[:width],None if bias is None else bias[:width])
    key=F.linear(tokens,attention.in_proj_weight[width:2*width],None if bias is None else bias[width:2*width])
    return torch.softmax((query@key.transpose(-2,-1))/np.sqrt(width),dim=-1).unsqueeze(1)


def routing_js_penalty(midpoint, left, right):
    """JS in natural-log units, averaged over examples, heads and query rows.

    Every final axis is a probability distribution. Only the midpoint routing
    receives a gradient; both endpoint distributions are detached.
    The theoretical range is [0, log(2)], independent of target units.
    """
    import torch
    if midpoint.shape!=left.shape or midpoint.shape!=right.shape or midpoint.ndim!=4 or midpoint.shape[-1]!=3:
        raise ValueError('Expected matching B x H x Q x 3 routing probabilities')
    for value in (midpoint,left,right):
        if (not torch.isfinite(value).all() or (value<0).any() or (value>1).any()
                or not torch.allclose(value.sum(-1),torch.ones_like(value.sum(-1)),rtol=1e-5,atol=1e-6)):
            raise ValueError('Invalid routing probabilities')
    target=.5*(left.detach()+right.detach())
    mixture=.5*(midpoint+target)
    tiny=torch.finfo(midpoint.dtype).tiny
    log_mix=mixture.clamp_min(tiny).log()
    divergence=.5*((midpoint*(midpoint.clamp_min(tiny).log()-log_mix)).sum(-1)
                     +(target*(target.clamp_min(tiny).log()-log_mix)).sum(-1))
    return divergence.mean().clamp_min(0.)


def pair_coordinates(x,pairs):
    import torch
    return torch.stack([torch.stack([x[:,i],x[:,j],x[:,i]*x[:,j],(x[:,i]-x[:,j])**2],dim=1) for i,j in pairs],dim=1)


def global_relation_attention(tokens, attention, logits):
    """Use MHA V/output projections with shared, input-independent routing.

    Returned weights have Bx3x3 shape solely to expose the same matrix for each
    sample. Neither query batching nor token coordinates change this matrix.
    """
    import torch
    from torch.nn import functional as F
    w=attention.embed_dim
    if attention.num_heads!=1 or tokens.ndim!=3 or tokens.shape[-1]!=w or logits.shape!=(tokens.shape[1],tokens.shape[1]):
        raise ValueError('Expected one-head MHA and matching relation logits')
    value_bias=None if attention.in_proj_bias is None else attention.in_proj_bias[2*w:]
    values=F.linear(tokens,attention.in_proj_weight[2*w:],value_bias)
    weights=torch.softmax(logits,dim=-1)
    attended=F.linear(torch.matmul(weights,values),attention.out_proj.weight,attention.out_proj.bias)
    return attended,weights.unsqueeze(0).expand(len(tokens),-1,-1)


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
            if p['relation_mode']!='scalar':
                n=p['relation_pair_count']
                self.relation_weight=nn.Parameter(torch.randn(n,4,w)*.15)
                self.relation_bias=nn.Parameter(torch.zeros(n,w))
                if p['relation_mode'] in ('vector_attention','global_attention'):
                    self.relation_attention=nn.MultiheadAttention(w,1,batch_first=True)
                if p['relation_mode']=='global_attention':
                    # Zero allocation consumes no RNG; every old MHA/backbone
                    # parameter matches the sample-routing parent initially.
                    self.global_relation_logits=nn.Parameter(torch.zeros(n,n))
        def routing(self,x):
            if p['relation_mode']!='vector_attention' or p['relation_pair_count']!=3:
                raise ValueError('Routing view requires three-token sample Attention')
            tokens=pair_coordinates(x,pairs[-3:])
            rh=torch.nn.functional.gelu(torch.einsum('bpi,piw->bpw',tokens,self.relation_weight)+self.relation_bias)
            return routing_probabilities(self.relation_attention,rh)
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
                if p['relation_mode']!='scalar':
                    n=p['relation_pair_count']
                    tokens=pair_coordinates(x,pairs[-n:])
                    rh=torch.nn.functional.gelu(torch.einsum('bpi,piw->bpw',tokens,self.relation_weight)+self.relation_bias)
                    if p['relation_mode']=='vector_attention':
                        attended,_=self.relation_attention(rh,rh,rh,need_weights=False)
                        rh=rh+attended
                    elif p['relation_mode']=='global_attention':
                        attended,_=global_relation_attention(rh,self.relation_attention,self.global_relation_logits)
                        rh=rh+attended
                    ph=torch.cat([ph[:,:len(pairs)-n],rh],dim=1)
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


def _stage(x, y, cols, p, seed, *, stop_x=None, stop_y=None, epochs=None):
    import torch

    center = x.mean(0)
    scale = x.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    loss_scale = y[:, cols].mean(0)
    tx = torch.tensor((x - center) / scale, dtype=torch.float32)
    ty = torch.tensor(y[:, cols], dtype=torch.float32)
    ls = torch.tensor(loss_scale, dtype=torch.float32)
    consistency = p.get('routing_consistency_weight', 0.)
    neighbors = None
    if consistency:
        neighbors = fit_neighbors(x, p['input_features'].index('spout_no'))['index']
        eligible = np.flatnonzero(neighbors >= 0)
        if not len(eligible):
            raise ValueError('No eligible same-spout training neighbor for consistency')
    model = _model(x.shape[1], y, cols, p, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"])
    auxiliary = p["mode"] == "auxiliary_quantiles"
    qlevels = torch.tensor([.1, .9], dtype=torch.float32)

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
        if consistency:
            with torch.no_grad():
                anchors=tx[eligible];partners=tx[neighbors[eligible]]
                penalty=float(routing_js_penalty(model.backbone.routing(.5*(anchors+partners)),
                    model.backbone.routing(anchors),model.backbone.routing(partners)))
            row.update(train_routing_consistency_penalty=penalty,
                       train_total_objective=float(train_mae.mean()) + consistency * penalty)
        if stop_y is not None:
            stop_output = infer(stop_x)
            stop_median = stop_output[:, :, 1] if auxiliary else stop_output
            stop_mae = (np.abs(stop_median - stop_y[:, cols]) / loss_scale).mean(0)
            row.update(inner_stop_normalized_mae=float(stop_mae.mean()),
                       inner_stop_target_normalized_mae=stop_mae.tolist())
        curve.append(row)
        return row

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
            output = model(tx[ids])
            loss = loss_for(output, ty[ids])
            if consistency:
                valid = neighbors[ids] >= 0
                if valid.any():
                    anchors, partners = ids[valid], neighbors[ids[valid]]
                    with torch.no_grad():
                        anchor_routing=model.backbone.routing(tx[anchors])
                        partner_routing=model.backbone.routing(tx[partners])
                    midpoint_routing=model.backbone.routing(.5*(tx[anchors]+tx[partners]))
                    loss=loss+consistency*routing_js_penalty(midpoint_routing,anchor_routing,partner_routing)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite distribution training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        actual_epochs = epoch
        if epoch % p["eval_every"] == 0 or epoch == maximum:
            row = measure(epoch)
            if stop_y is not None:
                value = row["inner_stop_normalized_mae"]
                if value < best_loss - 1e-10:
                    best_loss, best_epoch, last_improvement = value, epoch, epoch
                if epoch >= p["min_epochs"] and epoch - last_improvement >= p["patience"]:
                    break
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
        "routing_consistency_weight": float(consistency), "routing_consistency_active": bool(consistency),
    }
    if consistency:
        meta.update(neighbor_indices=neighbors.tolist(), neighbor_fit_rows=len(x),
                    neighbor_fit_sha256=_hash_arrays(x), neighbor_indices_sha256=_hash_arrays(neighbors),
                    consistency_pairs=len(eligible), singleton_rows=int((neighbors < 0).sum()),
                    neighbor_scope='Current stage fitting rows only; same spout_no; self excluded',
                    neighbor_distance='Euclidean on selected features standardized by current fitting rows',
                    synthetic_midpoints_are_labeled_data=False,
                    consistency_assumption='Routing distributions vary consistently between real same-spout fitting neighbors',
                    consistency_endpoint_gradients=False,
                    regularization_target='3x3 sample-conditioned Attention routing, not predicted outputs',
                    routing_divergence='Jensen-Shannon in natural-log units; mean over sample/head/query; upper bound log(2)',
                    output_linearity_regularization=False,additional_architecture_parameters=0)
    if stop_y is not None:
        meta["best_inner_stop_normalized_mae"] = best_loss
    if p['relation_mode']=='global_attention':
        meta.update(relation_routing_weights=torch.softmax(model.backbone.global_relation_logits.detach(),dim=-1).cpu().numpy().tolist(),
            sample_dependent_routing=False,routing_logit_parameters=p['relation_pair_count']**2,
            unused_qk_parameters=2*p['width']**2+2*p['width'],
            routing_initialization='Uniform shared 3x3 weights; MHA value/output maps match sample Attention initialization',
            parameter_count_note='Trainable count includes retained Q/K storage; Q/K slices receive no data gradient in global mode')
    return infer, meta


def fit_predict(recipe, X_train, y_train, X_eval, seed=260927, feature_names=None):
    """Return positive Nx2 predictions and metadata with ndarray diagnostics.

    Inactive targets are training medians solely to keep the shape valid. The
    caller MUST replace their columns with its frozen champion predictions.
    Quantile arrays, when present, have shape N x 2 x 3; inactive target columns
    are NaN and must never be deployed. Models are refitted, not serialized here.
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
    with threadpool_limits(limits=1):
        _, inner = _stage(x[train_ids], y[train_ids], cols, p, seed,
                          stop_x=x[stop_ids], stop_y=y[stop_ids])
        infer, final = _stage(x, y, cols, p, seed, epochs=inner["selected_epochs"])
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
        "structural_change": "Declared pair channels: "+p["interaction_kind"]+"; relation representation: "+p["relation_mode"],
        "active_target_indices": cols, "train_predictions": train_prediction,
        "inner": inner, "inner_train_indices": train_ids.tolist(), "inner_stop_indices": stop_ids.tolist(),
        "inner_indices_sha256": _hash_arrays(train_ids, stop_ids), "fit_count": 2,
        "actual_fit_count": 2, "actual_fit_count_is_lower_bound": False,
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
    if p['routing_consistency_weight']:
        final['loss'] += ' + fixed_weight_1_detached_neighbor_midpoint_routing_JS'
        final['structural_change'] += '; training-only routing consistency; architecture unchanged'
    if auxiliary:
        eq = np.full((len(xe), 2, 3), np.nan)
        tq = np.full((len(x), 2, 3), np.nan)
        eq[:, cols, :] = eval_out
        tq[:, cols, :] = train_out
        final.update(eval_quantiles=eq, train_quantiles=tq, quantile_levels=[.1, .5, .9],
                     quantile_ordering="positive logmedian minus/plus softplus gaps; noncrossing by construction")
    return prediction, final
