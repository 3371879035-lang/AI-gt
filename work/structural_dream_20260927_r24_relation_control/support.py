"""Empirical anchor projection child of the frozen R14 sparse correction.

The selector learns soft undirected edge logits from cross-fitted Time errors.
Its weights are discarded. Exactly three edges are then retained and a fresh,
identically initialized single-layer correction is fitted on that fixed graph.
Only the final correction is projected. The graph selector is unchanged.
Orthogonality holds for low-order additive basis columns on fixed training
anchors only, not the whole training distribution or population.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
_source = HERE.parent / 'structural_dream_20260927_r07_crossfit' / 'neural.py'
_spec = importlib.util.spec_from_file_location('_r14_exact_parent', _source)
parent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parent)
_fit_main = parent._fit_main
_state_hash = parent._state_hash
_split = parent._split
MAIN_SHA256 = parent.MAIN_SHA256
PARENT_ADAPTER_SHA256 = hashlib.sha256(_source.read_bytes()).hexdigest()
_manifest_path = HERE.parent / 'structural_dream_20260927_r03_submission' / 'MANIFEST.json'
FROZEN_MAIN_RECIPE = parent.main.validate_recipe(json.loads(_manifest_path.read_text('utf8'))['recipe'])
MANIFEST_SHA256 = hashlib.sha256(_manifest_path.read_bytes()).hexdigest()

DEFAULTS = dict(family='learned_sparse_graph', target_scope='time', mechanism='residual',
    graph_mode='declared', main_recipe=None, edge_budget=3, attention_width=32,
    attention_depth=1, attention_scale=.1, crossfit_folds=3,
    residual_max_epochs=120, residual_min_epochs=30, residual_patience=20,
    residual_lr=.001, residual_weight_decay=.003, residual_early_stop_min_delta=1e-6,
    selector_epochs=30, selector_lr=.01, selector_sparsity=.0001,
    support_projection=True, anchor_count=128)


def validate_recipe(recipe):
    if not isinstance(recipe, dict):
        raise TypeError('recipe must be a dictionary')
    unknown = set(recipe) - set(DEFAULTS)
    if unknown:
        raise ValueError('Unknown fields: ' + ', '.join(sorted(unknown)))
    p = copy.deepcopy({**DEFAULTS, **recipe})
    if type(p['support_projection']) is not bool:
        raise ValueError('support_projection must be boolean')
    if isinstance(p['anchor_count'], (bool, np.bool_)) or not isinstance(p['anchor_count'], (int, np.integer)) or p['anchor_count'] != 128:
        raise ValueError('anchor_count is fixed to 128')
    p['anchor_count'] = int(p['anchor_count'])
    if p['main_recipe'] is None:
        p['main_recipe'] = copy.deepcopy(FROZEN_MAIN_RECIPE)
    p['main_recipe'] = parent.main.validate_recipe(p['main_recipe'])
    if p['main_recipe'] != FROZEN_MAIN_RECIPE:
        raise ValueError('Main recipe must exactly match Product submission MANIFEST')
    if p['family'] != DEFAULTS['family'] or p['target_scope'] != 'time':
        raise ValueError('R14 fixes a Time-only Product parent')
    if p['mechanism'] not in ('control', 'residual') or p['graph_mode'] not in ('declared', 'random', 'learned'):
        raise ValueError('Unknown mechanism or graph_mode')
    fixed = dict(edge_budget=3, attention_width=32, attention_depth=1, crossfit_folds=3)
    for k, value in fixed.items():
        if isinstance(p[k], (bool, np.bool_)) or not isinstance(p[k], (int, np.integer)) or p[k] != value:
            raise ValueError(f'{k} is fixed to {value}')
        p[k] = int(p[k])
    for k in ('residual_max_epochs', 'residual_min_epochs', 'residual_patience', 'selector_epochs'):
        if isinstance(p[k], (bool, np.bool_)) or not isinstance(p[k], (int, np.integer)) or p[k] < 0:
            raise ValueError(k + ' must be nonnegative integer')
        p[k] = int(p[k])
    if p['residual_patience'] < 1 or p['selector_epochs'] < 1 or p['residual_min_epochs'] > p['residual_max_epochs']:
        raise ValueError('Invalid epoch or patience budget')
    for k in ('attention_scale', 'residual_lr', 'residual_weight_decay',
              'residual_early_stop_min_delta', 'selector_lr', 'selector_sparsity'):
        v = p[k]
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number)) or not np.isfinite(v):
            raise ValueError(k + ' must be finite numeric')
        p[k] = float(v)
    if not (0 < p['attention_scale'] <= 1 and 0 < p['residual_lr'] <= .03 and
            0 < p['selector_lr'] <= .1 and 0 <= p['residual_weight_decay'] <= 1 and
            0 <= p['selector_sparsity'] <= .1 and 0 <= p['residual_early_stop_min_delta'] <= .01):
        raise ValueError('Invalid optimizer configuration')
    return p


def _allowed_mask(feature_count, edges):
    if len(edges) != 3:
        raise ValueError('Exactly three undirected edges required')
    seen = set()
    allowed = np.eye(feature_count, dtype=bool)
    for edge in edges:
        if len(edge) != 2 or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in edge):
            raise ValueError('Invalid edge endpoints')
        a, b = map(int, edge)
        if a == b or min(a, b) < 0 or max(a, b) >= feature_count:
            raise ValueError('Forbidden edge endpoint')
        key = tuple(sorted((a, b)))
        if key in seen:
            raise ValueError('Duplicate undirected edge')
        seen.add(key)
        allowed[a, b] = allowed[b, a] = True
    return allowed


def _parameter_hash(model):
    h = hashlib.sha256()
    for name, value in model.named_parameters():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _attention(feature_count, p, seed, edges, *, soft=False):
    import torch
    from torch import nn

    class Correction(nn.Module):
        def __init__(self):
            super().__init__()
            w = p['attention_width']
            self.feature_weight = nn.Parameter(torch.randn(feature_count, w)*.05)
            self.feature_bias = nn.Parameter(torch.randn(feature_count, w)*.05)
            layer = nn.TransformerEncoderLayer(w, 4, 2*w, dropout=0., activation='gelu',
                                              batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(w)
            self.head = nn.Linear(w, 1)
            self.skip = nn.Linear(feature_count, 1, bias=False)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            nn.init.zeros_(self.skip.weight)
            self.soft = soft
            if soft:
                pairs = list(itertools.combinations(range(feature_count), 2))
                self.register_buffer('edge_i', torch.tensor([a for a, _ in pairs]))
                self.register_buffer('edge_j', torch.tensor([b for _, b in pairs]))
                self.edge_logits = nn.Parameter(torch.full((len(pairs),), -2.))
            else:
                self.register_buffer('forbidden', torch.tensor(~_allowed_mask(feature_count, edges)))

        def forward(self, values):
            tokens = values[:, :, None]*self.feature_weight + self.feature_bias
            if self.soft:
                # Each undirected logit is a trainable log prior on attention.
                # The diagonal is always available; topology is hardened later.
                bias = torch.zeros((feature_count, feature_count), dtype=tokens.dtype, device=tokens.device)
                weights = torch.nn.functional.logsigmoid(self.edge_logits)
                bias[self.edge_i, self.edge_j] = weights
                bias[self.edge_j, self.edge_i] = weights
                mask = bias
            else:
                mask = self.forbidden
            h = self.blocks(tokens, mask=mask)
            return self.head(self.norm(h).mean(1)) + self.skip(values)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed)+1000003)
        result = Correction()
    return result


def _select_edges(x_scaled, y, anchor, p, seed, original_indices, gain):
    import torch
    started = time.perf_counter()
    names = p['main_recipe']['input_features']
    candidates = list(itertools.combinations(range(len(names)), 2))
    meta = dict(mode=p['graph_mode'], training_indices=np.asarray(original_indices).tolist(),
                candidate_edges=[list(v) for v in candidates], curve=[], optimizer_steps=0,
                state_sha256=None, edge_logits=None)
    if p['graph_mode'] == 'declared':
        edges = [tuple(sorted((names.index(a), names.index(b)))) for a, b in p['main_recipe']['pair_names']]
    elif p['graph_mode'] == 'random':
        ids = np.random.default_rng(int(seed)+1900009).choice(len(candidates), 3, replace=False)
        edges = [candidates[i] for i in ids]
    else:
        selector = _attention(len(names), p, seed, None, soft=True)
        other = [v for name, v in selector.named_parameters() if name != 'edge_logits']
        optimizer = torch.optim.AdamW([{'params': other, 'lr': p['residual_lr'],
            'weight_decay': p['residual_weight_decay']}, {'params': [selector.edge_logits],
            'lr': p['selector_lr'], 'weight_decay': 0.}])
        tx = torch.tensor(x_scaled, dtype=torch.float32)
        ty = torch.tensor(y[:, [1]], dtype=torch.float32)
        ta = torch.tensor(anchor, dtype=torch.float32)
        scale = float(y[:, 1].mean())
        rng = np.random.default_rng(int(seed)+2900017)
        for epoch in range(1, p['selector_epochs']+1):
            selector.train()
            total = 0.
            order = rng.permutation(len(tx))
            for start in range(0, len(order), p['main_recipe']['batch_size']):
                ix = order[start:start+p['main_recipe']['batch_size']]
                prediction = ta[ix]*torch.exp((gain*selector(tx[ix])).clamp(-5., 5.))
                raw_loss = torch.mean(torch.abs(prediction-ty[ix]))/scale
                penalty = p['selector_sparsity']*selector.edge_logits.sigmoid().mean()
                loss = raw_loss+penalty
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite graph selector loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(selector.parameters(), 5.)
                optimizer.step()
                total += float(raw_loss.detach())*len(ix)
                meta['optimizer_steps'] += 1
            meta['curve'].append(dict(epoch=epoch, training_normalized_mae=total/len(tx),
                mean_edge_gate=float(selector.edge_logits.detach().sigmoid().mean())))
        logits = selector.edge_logits.detach().cpu().numpy()
        # Stable order makes equal-logit ties deterministic, never label-ranked
        # using outer rows. The budget is exactly three, not a tuned threshold.
        chosen = np.argsort(-logits, kind='stable')[:3]
        edges = [candidates[i] for i in chosen]
        meta.update(state_sha256=_state_hash(selector), edge_logits=logits.tolist(),
                    parameters=sum(v.numel() for v in selector.parameters()),
                    weights_discarded=True, labels_used='current-stage training Time only')
    edges = sorted(edges)
    _allowed_mask(len(names), edges)
    meta.update(selected_edges=[list(v) for v in edges],
        selected_edge_names=[[names[a], names[b]] for a, b in edges],
        runtime_seconds=time.perf_counter()-started,
        selection_rule='three largest supervised edge logits' if p['graph_mode']=='learned' else p['graph_mode'])
    return edges, meta


def _crossfit_anchor(x, y, p, seed, original_indices):
    blocks = np.array_split(np.random.default_rng(int(seed)+700001).permutation(len(x)), 3)
    anchor = np.full((len(x), 1), np.nan)
    contracts = []
    for k, held in enumerate(blocks):
        fit = np.setdiff1d(np.arange(len(x)), held)
        if len(fit) < 30:
            raise ValueError('Crossfit teacher requires at least 30 fitting rows')
        _, infer, _, _, meta = _fit_main(x[fit], y[fit], p, seed, np.asarray(original_indices)[fit])
        anchor[held] = infer(x[held])
        contracts.append(dict(fold=k, fit_indices=np.asarray(original_indices)[fit].tolist(),
            held_indices=np.asarray(original_indices)[held].tolist(),
            main_selection_train_indices=meta['main_selection_train_indices'],
            main_selection_stop_indices=meta['main_selection_stop_indices'],
            selected_epochs=meta['selected_epochs'], fitted_state_sha256=meta['fitted_state_sha256']))
    if not np.isfinite(anchor).all():
        raise RuntimeError('Incomplete crossfit supervision')
    return anchor, contracts


def support_basis(values):
    import torch
    return torch.cat([torch.ones_like(values[:, :1]), values, values.square()], dim=1)


def project_on_training_support(base, training_values, anchor_count=128):
    """Differentiable correction projection on a fixed prefix of training rows.

    Double precision pinv handles redundant columns (e.g. binary z squared).
    No query rows enter anchor selection, the basis, or its inverse.
    """
    import torch
    from torch import nn
    if training_values.ndim != 2 or not len(training_values) or not torch.isfinite(training_values).all():
        raise ValueError('Finite nonempty training anchor matrix required')
    if isinstance(anchor_count, bool) or not isinstance(anchor_count, int) or anchor_count < 1:
        raise ValueError('Positive anchor count required')
    class SupportProjection(nn.Module):
        def __init__(self):
            super().__init__(); self.base = base
            anchors = training_values[:anchor_count].detach().clone()
            self.register_buffer('anchor_values', anchors)
            basis = support_basis(anchors.double())
            self.register_buffer('basis_inverse', torch.linalg.pinv(basis, rtol=1e-10))
            self.basis_rank = int(torch.linalg.matrix_rank(basis, rtol=1e-10))
        def forward(self, values):
            raw = self.base(values)
            # Preserve the gradient through g(anchor); only coordinates and B+
            # are fixed buffers. Query batching does not alter the coefficient.
            coefficient = self.basis_inverse @ self.base(self.anchor_values).double()
            removed = support_basis(values.double()) @ coefficient
            return raw - removed.to(raw.dtype)
    return SupportProjection()


def _stage(x, y, xe, p, seed, original_indices, *, stop_y=None, fixed_epochs=None):
    import torch
    model, infer, center, scale, main_meta = _fit_main(x, y, p, seed, original_indices)
    before = _state_hash(model)
    fitted_main = infer(x).astype(np.float64)
    main_eval = infer(xe).astype(np.float64)
    tx = torch.tensor((x-center)/scale, dtype=torch.float32)
    ty = torch.tensor(y[:, [1]], dtype=torch.float32)
    loss_scale = float(y[:, 1].mean())
    gain = p['attention_scale']*max(float(np.log(y[:, 1]).std()), 1e-6)
    anchor, contracts = _crossfit_anchor(x, y, p, seed, original_indices)
    edges, selection = _select_edges(tx.numpy(), y, anchor, p, seed, original_indices, gain)
    correction = _attention(x.shape[1], p, seed, edges)
    projection_meta = dict(enabled=p['support_projection'], anchor_count=0,
        scope='Low-order additive orthogonality on fixed training anchors only; not population orthogonality')
    if p['support_projection']:
        correction = project_on_training_support(correction, tx, p['anchor_count'])
        n_anchor = len(correction.anchor_values)
        projection_meta.update(anchor_count=n_anchor,
            anchor_indices=np.asarray(original_indices)[:n_anchor].tolist(),
            basis_columns=1+2*x.shape[1], basis_rank=correction.basis_rank,
            basis='[1, z, z^2]', pseudoinverse_rtol=1e-10,
            anchor_sha256=hashlib.sha256(correction.anchor_values.numpy().tobytes()).hexdigest(),
            gradient_through_anchor_outputs=True, query_rows_used=False)
    initial_hash = _parameter_hash(correction)
    ta = torch.tensor(anchor, dtype=torch.float32)
    optimizer = torch.optim.AdamW(correction.parameters(), lr=p['residual_lr'],
                                  weight_decay=p['residual_weight_decay'])
    bs = p['main_recipe']['batch_size']

    def predict(values):
        correction.eval()
        z = torch.tensor((values-center)/scale, dtype=torch.float32)
        with torch.no_grad():
            parts = [model(z[s:s+bs])*torch.exp((gain*correction(z[s:s+bs])).clamp(-5., 5.))
                     for s in range(0, len(z), bs)]
        return torch.cat(parts).numpy().astype(np.float64)

    best_epoch, best_loss, stale = 0, None, 0
    curve = []
    if stop_y is not None:
        best_loss = float(np.abs(predict(xe)[:, 0]-stop_y[:, 1]).mean()/loss_scale)
        curve.append(dict(epoch=0, inner_stop_normalized_mae=best_loss))
    epochs = p['residual_max_epochs'] if fixed_epochs is None else int(fixed_epochs)
    rng = np.random.default_rng(seed)
    epoch, steps = 0, 0
    for epoch in range(1, epochs+1):
        correction.train()
        total = 0.
        order = rng.permutation(len(x))
        for start in range(0, len(order), bs):
            ix = order[start:start+bs]
            prediction = ta[ix]*torch.exp((gain*correction(tx[ix])).clamp(-5., 5.))
            loss = torch.mean(torch.abs(prediction-ty[ix]))/loss_scale
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite sparse correction loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(correction.parameters(), 5.)
            optimizer.step()
            steps += 1
            total += float(loss.detach())*len(ix)
        row = dict(epoch=epoch, inner_fit_normalized_mae=total/len(x))
        if stop_y is not None:
            score = float(np.abs(predict(xe)[:, 0]-stop_y[:, 1]).mean()/loss_scale)
            row['inner_stop_normalized_mae'] = score
            if score < best_loss-p['residual_early_stop_min_delta']:
                best_loss, best_epoch, stale = score, epoch, 0
            else:
                stale += 1
        curve.append(row)
        if stop_y is not None and epoch >= p['residual_min_epochs'] and stale >= p['residual_patience']:
            break
    if _state_hash(model) != before:
        raise RuntimeError('Frozen Product parent changed')
    return predict(xe), dict(main=main_meta, main_state_before=before, main_state_after=_state_hash(model),
        main_frozen=True, main_selected_epochs=main_meta['selected_epochs'],
        main_training_predictions=fitted_main, main_evaluation_predictions=main_eval,
        training_predictions=predict(x), residual_selected_epochs=best_epoch if stop_y is not None else epochs,
        residual_executed_epochs=epoch, curve=curve, best_inner_stop_normalized_mae=best_loss,
        residual_gain=gain, residual_state_sha256=_state_hash(correction),
        residual_initial_parameter_sha256=initial_hash,
        residual_parameters=sum(v.numel() for v in correction.parameters()), optimizer_steps=steps,
        selected_edges=[list(v) for v in edges], selected_edge_names=selection['selected_edge_names'],
        graph_selection=selection, crossfit_contract=contracts,
        residual_supervision_anchor_sha256=hashlib.sha256(anchor.tobytes()).hexdigest(),
        attention_pooling='token_norm', anchor_mode='crossfit',
        residual_supervision_anchor_wmape=float(np.abs(anchor[:, 0]-y[:, 1]).sum()/y[:, 1].sum()),
        residual_bound='exp(clamp(delta_log_time,-5,5))', support_projection=projection_meta)


def fit_predict(recipe, X_train, y_train, X_eval, seed=260927, feature_names=None):
    import torch
    started = time.perf_counter()
    p = validate_recipe(recipe)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('Seed must be a nonnegative integer')
    seed = int(seed)
    x, y, xe = [np.asarray(v, dtype=np.float64) for v in (X_train, y_train, X_eval)]
    if (x.ndim != 2 or xe.ndim != 2 or y.shape != (len(x), 2) or xe.shape[1] != x.shape[1] or
        len(x) < 60 or len(xe) < 1 or not all(np.isfinite(v).all() for v in (x, y, xe)) or (y <= 0).any()):
        raise ValueError('Finite feature matrices, >=60 training rows and positive Nx2 targets required')
    if feature_names is None or len(feature_names) != x.shape[1] or len(set(feature_names)) != len(feature_names):
        raise ValueError('Unique matching feature_names required')
    feature_names = list(feature_names)
    names = p['main_recipe']['input_features']
    if any(name not in feature_names for name in names):
        raise ValueError('Missing Product input feature')
    ids = [feature_names.index(name) for name in names]
    x, xe = x[:, ids], xe[:, ids]
    tr, stop = _split(len(x), seed, p['main_recipe']['inner_fraction'])
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if p['mechanism'] == 'control':
            model, infer, _, _, meta = _fit_main(x, y, p, seed, np.arange(len(x)))
            values, train_values = infer(xe), infer(x)
            final = dict(main=meta, main_state_before=_state_hash(model), main_state_after=_state_hash(model),
                         main_frozen=True, residual_selected_epochs=0, selected_edges=[], inner=None,
                         graph_selection=None, exact_main_control=True)
            main_values, main_train = values.copy(), train_values.copy()
        else:
            _, inner = _stage(x[tr], y[tr], x[stop], p, seed, tr, stop_y=y[stop])
            values, final = _stage(x, y, xe, p, seed, np.arange(len(x)),
                                  fixed_epochs=inner['residual_selected_epochs'])
            train_values = final.pop('training_predictions')
            main_values = final.pop('main_evaluation_predictions')
            main_train = final.pop('main_training_predictions')
            # Preserve curves/contracts, but do not duplicate prediction arrays
            # inside the JSON-bound inner metadata.
            for key in ('training_predictions', 'main_evaluation_predictions', 'main_training_predictions'):
                inner.pop(key, None)
            final['inner'] = inner
    pred = np.tile(np.median(y, 0), (len(xe), 1))
    fitted = np.tile(np.median(y, 0), (len(x), 1))
    main_pred, main_fitted = pred.copy(), fitted.copy()
    pred[:, [1]], fitted[:, [1]] = values, train_values
    main_pred[:, [1]], main_fitted[:, [1]] = main_values, main_train
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise FloatingPointError('Invalid final prediction')
    final.update(recipe=p, seed=seed, family=p['family'], target_scope='time',
        train_predictions=fitted, main_eval_predictions=main_pred, main_train_predictions=main_fitted,
        inner_train_indices=tr.tolist(), inner_stop_indices=stop.tolist(),
        evaluation_labels_used=False, evaluation_features_used_for_fitting=False,
        graph_selection_uses_stopping_rows=False, final_graph_refit_on_all_training_rows=True,
        main_source_sha256=MAIN_SHA256, parent_adapter_sha256=PARENT_ADAPTER_SHA256,
        manifest_sha256=MANIFEST_SHA256, exact_main_recipe=True,
        train_rows=len(x), evaluation_rows=len(xe), runtime_seconds=time.perf_counter()-started,
        loss='raw_Time_normalized_MAE', compute_matching='same final capacity; learned selector adds measured work',
        fit_count=2 if p['mechanism']=='control' else 16)
    return pred, final
