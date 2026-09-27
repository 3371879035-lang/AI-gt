"""Cross-fitted residual learning on the exact ProductAugmented main.

The byte-identical baseline source is kept in distribution.py. Its _stage
inference closure is hash-bound and contains the fitted torch model; extracting
that model lets the adapter preserve initialization and training operations
without monkeypatching or changing the baseline source.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import math
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
MAIN_SHA256 = 'a73f0569aa44fcb9d3273301dd01525d4817e676ffaf544474aadcea8a2cc170'
if hashlib.sha256((HERE/'distribution.py').read_bytes()).hexdigest() != MAIN_SHA256:
    raise RuntimeError('Exact main source changed')
_spec = importlib.util.spec_from_file_location('_exact_product_augmented', HERE/'distribution.py')
main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main)

DEFAULTS = dict(family='exact_champion_residual', target_scope='time',
    mechanism='control', main_recipe=None, attention_width=32, attention_scale=.1,
    attention_depth=1, residual_max_epochs=240, residual_min_epochs=30,
    residual_patience=30, residual_lr=.001, residual_weight_decay=.003,
    residual_early_stop_min_delta=1e-6, anchor_mode='in_sample', residual_arch='attention', crossfit_folds=3)


def validate_recipe(recipe):
    unknown = set(recipe)-set(DEFAULTS)
    if unknown:
        raise ValueError('Unknown fields: '+', '.join(sorted(unknown)))
    p = {**DEFAULTS, **recipe}
    if p['family'] != DEFAULTS['family'] or p['target_scope'] != 'time':
        raise ValueError('This experiment fixes a Time-only exact champion main')
    if p['mechanism'] not in ('control', 'frozen_sparse_residual'):
        raise ValueError('Unknown mechanism')
    if not isinstance(p['main_recipe'], dict):
        raise ValueError('Explicit main_recipe required')
    p['main_recipe'] = main.validate_recipe(p['main_recipe'])
    q = p['main_recipe']
    if (q['mode'] != 'median_mae' or q['target_scope'] != 'time' or
        q['backbone'] != 'additive' or q['interaction_kind'] != 'product_augmented' or
        not q['pair_names'] or not q['input_features']):
        raise ValueError('Requires the ProductAugmented Time median backbone')
    for key in ('attention_width', 'attention_depth', 'residual_max_epochs',
                'residual_min_epochs', 'residual_patience'):
        if isinstance(p[key], (bool, np.bool_)) or not isinstance(p[key], (int, np.integer)) or p[key] < 1:
            raise ValueError(key+' must be positive integer')
        p[key] = int(p[key])
    if p['attention_width'] % 4 or not 4 <= p['attention_width'] <= 128 or p['attention_depth'] != 1:
        raise ValueError('Fixed single sparse layer; width must be a multiple of four')
    if p['residual_min_epochs'] > p['residual_max_epochs']:
        raise ValueError('Minimum epochs exceed maximum')
    for key in ('attention_scale', 'residual_lr', 'residual_weight_decay', 'residual_early_stop_min_delta'):
        if isinstance(p[key], (bool, np.bool_)) or not np.isfinite(p[key]):
            raise ValueError(key+' must be finite numeric')
        p[key] = float(p[key])
    if not (0 < p['attention_scale'] <= 1 and 0 < p['residual_lr'] <= .03 and
            0 <= p['residual_weight_decay'] <= 1 and 0 <= p['residual_early_stop_min_delta'] <= .01):
        raise ValueError('Invalid optimization parameters')
    if p['anchor_mode'] not in ('in_sample', 'crossfit') or p['residual_arch'] not in ('attention', 'affine'):
        raise ValueError('Unknown residual supervision or architecture')
    if p['crossfit_folds'] != 3 or isinstance(p['crossfit_folds'], bool):
        raise ValueError('This comparison fixes three crossfit folds')
    return p


def _state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _split(n, seed, fraction):
    order = np.random.default_rng(seed).permutation(n)
    k = max(1, int(math.ceil(n*fraction)))
    return order[k:], order[:k]


def _fit_main(x, y, p, seed, original_indices):
    """Replay exactly the original baseline's two stages on these rows only.

    x is already feature-selected exactly as distribution.fit_predict selects
    it. No outer stopping labels or inference rows are accepted here.
    """
    import torch
    q = p['main_recipe']
    tr, va = _split(len(x), seed, q['inner_fraction'])
    _, inner = main._stage(x[tr], y[tr], [1], q, seed,
                           stop_x=x[va], stop_y=y[va])
    infer, final = main._stage(x, y, [1], q, seed, epochs=inner['selected_epochs'])
    closure = inspect.getclosurevars(infer).nonlocals
    if not {'model', 'center', 'scale'}.issubset(closure) or not isinstance(closure['model'], torch.nn.Module):
        raise RuntimeError('Hash-bound baseline inference contract changed')
    model = closure['model']
    if _state_hash(model) != final['fitted_state_sha256']:
        raise RuntimeError('Captured baseline model differs from original training receipt')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    model.eval()
    final = {**final, 'inner': inner,
        'main_training_indices': np.asarray(original_indices).tolist(),
        'main_selection_train_indices': np.asarray(original_indices)[tr].tolist(),
        'main_selection_stop_indices': np.asarray(original_indices)[va].tolist(),
        'main_source_sha256': MAIN_SHA256}
    return model, infer, np.asarray(closure['center']), np.asarray(closure['scale']), final


def _attention(feature_count, p, seed):
    import torch
    from torch import nn
    if p['residual_arch'] == 'affine':
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+1000003)
            result = nn.Linear(feature_count, 1)
            nn.init.zeros_(result.weight)
            nn.init.zeros_(result.bias)
        return result
    q = p['main_recipe']
    allowed = np.eye(feature_count, dtype=bool)
    for a, b in q['pair_names']:
        i, j = q['input_features'].index(a), q['input_features'].index(b)
        allowed[i, j] = allowed[j, i] = True

    class SparseCorrection(nn.Module):
        def __init__(self):
            super().__init__()
            w = p['attention_width']
            self.feature_weight = nn.Parameter(torch.randn(feature_count, w)*.05)
            self.feature_bias = nn.Parameter(torch.randn(feature_count, w)*.05)
            block = nn.TransformerEncoderLayer(w, nhead=4, dim_feedforward=2*w,
                dropout=0., activation='gelu', batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(block, 1, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(w)
            self.head = nn.Linear(w, 1)
            self.skip = nn.Linear(feature_count, 1, bias=False)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            nn.init.zeros_(self.skip.weight)
            self.register_buffer('forbidden', torch.tensor(~allowed, dtype=torch.bool))

        def forward(self, x):
            tokens = x[:, :, None]*self.feature_weight+self.feature_bias
            h = self.blocks(tokens, mask=self.forbidden)
            return self.head(self.norm(h).mean(1))+self.skip(x)

    # Attention construction must not consume the main model's random stream.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+1000003)
        result = SparseCorrection()
    return result



def _crossfit_anchor(x, y, p, seed, original_indices):
    """Each row's anchor is predicted by a main that never saw that row's label.

    Only the current stage's training rows enter this function. Outer/residual
    stopping rows cannot enter any main fit or its epoch selection.
    """
    n = len(x)
    blocks = np.array_split(np.random.default_rng(seed+700001).permutation(n), p['crossfit_folds'])
    result = np.full((n, 1), np.nan)
    coverage = np.zeros(n, dtype=int)
    contracts = []
    for k, held in enumerate(blocks):
        fit = np.setdiff1d(np.arange(n), held)
        if len(fit) < 30:
            raise ValueError('Crossfit main needs at least 30 fit rows')
        _, infer, _, _, meta = _fit_main(x[fit], y[fit], p, seed, np.asarray(original_indices)[fit])
        result[held] = infer(x[held])
        coverage[held] += 1
        train_ids = set(meta['main_training_indices'])
        held_ids = np.asarray(original_indices)[held].tolist()
        assert not train_ids.intersection(held_ids)
        contracts.append(dict(fold=k, fit_indices=sorted(train_ids), held_indices=held_ids,
            main_selection_train_indices=meta['main_selection_train_indices'],
            main_selection_stop_indices=meta['main_selection_stop_indices'],
            selected_epochs=meta['selected_epochs'], fitted_state_sha256=meta['fitted_state_sha256']))
    if not np.all(coverage == 1) or not np.isfinite(result).all():
        raise RuntimeError('Incomplete crossfit supervision')
    return result, contracts


def _stage(x, y, xe, p, seed, original_indices, *, stop_y=None, fixed_epochs=None):
    import torch
    model, infer_main, center, scale, main_meta = _fit_main(x, y, p, seed, original_indices)
    before = _state_hash(model)
    attention = _attention(x.shape[1], p, seed)
    bs = p['main_recipe']['batch_size']
    tx = torch.tensor((x-center)/scale, dtype=torch.float32)
    ty = torch.tensor(y[:, [1]], dtype=torch.float32)
    mean_y = float(y[:, 1].mean())
    gain = p['attention_scale']*max(float(np.log(y[:, 1]).std()), 1e-6)
    # Baseline outputs are detached; its parameters and buffers remain frozen.
    fitted_anchor = infer_main(x)
    if p['anchor_mode'] == 'crossfit':
        supervision_anchor, crossfit_contract = _crossfit_anchor(x, y, p, seed, original_indices)
    else:
        supervision_anchor, crossfit_contract = fitted_anchor, []
    anchor = torch.tensor(supervision_anchor, dtype=torch.float32)
    main_evaluation = infer_main(xe).astype(np.float64)
    optimizer = torch.optim.AdamW(attention.parameters(), lr=p['residual_lr'],
                                  weight_decay=p['residual_weight_decay'])

    def predict(values):
        attention.eval()
        model.eval()
        a = torch.tensor((values-center)/scale, dtype=torch.float32)
        out = []
        with torch.no_grad():
            for start in range(0, len(a), bs):
                z = a[start:start+bs]
                # Numerical safeguard only bounds the multiplicative correction
                # to exp(+/-5); zero correction is exactly the original main.
                out.append((model(z)*torch.exp((gain*attention(z)).clamp(-5., 5.))).numpy())
        return np.concatenate(out).astype(np.float64)

    curve = []
    best_epoch, best_loss, stale = 0, float('inf'), 0
    if stop_y is not None:
        best_loss = float(np.abs(predict(xe)[:, 0]-stop_y[:, 1]).mean()/mean_y)
        curve.append(dict(epoch=0, inner_stop_normalized_mae=best_loss))
    epochs = p['residual_max_epochs'] if fixed_epochs is None else int(fixed_epochs)
    rng = np.random.default_rng(seed)
    epoch = 0
    for epoch in range(1, epochs+1):
        attention.train()
        order = rng.permutation(len(x))
        total = 0.
        for start in range(0, len(order), bs):
            ids = order[start:start+bs]
            pred = anchor[ids]*torch.exp((gain*attention(tx[ids])).clamp(-5., 5.))
            loss = torch.mean(torch.abs(pred-ty[ids])/mean_y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite exact-main residual loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(attention.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach())*len(ids)
        if stop_y is not None:
            score = float(np.abs(predict(xe)[:, 0]-stop_y[:, 1]).mean()/mean_y)
            curve.append(dict(epoch=epoch, inner_fit_normalized_mae=total/len(x),
                              inner_stop_normalized_mae=score))
            if score < best_loss-p['residual_early_stop_min_delta']:
                best_loss, best_epoch, stale = score, epoch, 0
            else:
                stale += 1
            if epoch >= p['residual_min_epochs'] and stale >= p['residual_patience']:
                break
    if _state_hash(model) != before:
        raise RuntimeError('Frozen exact main changed while training correction')
    evaluation, training = predict(xe), predict(x)
    def clipping_diagnostic(values):
        a = torch.tensor((values-center)/scale, dtype=torch.float32)
        count, largest = 0, 0.
        attention.eval()
        with torch.no_grad():
            for start in range(0, len(a), bs):
                d = (gain*attention(a[start:start+bs])).abs()
                count += int((d > 5.).sum())
                largest = max(largest, float(d.max()))
        return dict(clipped_values=count, max_abs_log_correction=largest)
    meta = dict(main=main_meta, main_state_before=before, main_state_after=_state_hash(model),
        main_frozen=True, main_selected_epochs=main_meta['selected_epochs'],
        residual_selected_epochs=best_epoch if stop_y is not None else epochs,
        residual_executed_epochs=epoch, curve=curve,
        best_inner_stop_normalized_mae=best_loss if stop_y is not None else None,
        residual_gain=gain, residual_gain_definition='0.1 * std(log(Time)) of current stage training rows',
        loss_scale=mean_y, main_parameters=sum(v.numel() for v in model.parameters()),
        residual_parameters=sum(v.numel() for v in attention.parameters()),
        main_training_predictions=fitted_anchor.astype(np.float64),
        crossfit_contract=crossfit_contract, anchor_mode=p['anchor_mode'], residual_arch=p['residual_arch'],
        residual_supervision_anchor_sha256=hashlib.sha256(supervision_anchor.tobytes()).hexdigest(),
        residual_supervision_anchor_wmape=float(np.abs(supervision_anchor[:, 0]-y[:, 1]).sum()/y[:, 1].sum()),
        full_fit_main_train_wmape=float(np.abs(fitted_anchor[:, 0]-y[:, 1]).sum()/y[:, 1].sum()),
        main_evaluation_predictions=main_evaluation, training_predictions=training,
        residual_eval_contribution_mae=float(np.abs(evaluation-main_evaluation).mean()),
        residual_train_contribution_mae=float(np.abs(training-fitted_anchor).mean()),
        residual_state_sha256=_state_hash(attention),
        residual_bound='exp(clamp(delta_log_time,-5,5)); numerical safeguard, not tuned',
        evaluation_clipping=clipping_diagnostic(xe), training_clipping=clipping_diagnostic(x),
        attention_graph='declared_pairs', attention_pooling='token_norm',
        attention_input_features=p['main_recipe']['input_features'], product_tokens=False,
        optimizer_steps=epoch*int(math.ceil(len(x)/bs)))
    return evaluation, meta


def fit_predict(recipe, X_train, y_train, X_eval, seed=260927, feature_names=None):
    import torch
    started = time.perf_counter()
    p = validate_recipe(recipe)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('Seed must be nonnegative integer')
    x, y, xe = map(lambda v: np.asarray(v, dtype=np.float64), (X_train, y_train, X_eval))
    if (x.ndim != 2 or xe.ndim != 2 or y.shape != (len(x), 2) or xe.shape[1] != x.shape[1]
        or len(x) < 40 or len(xe) < 1 or not all(np.isfinite(v).all() for v in (x, y, xe)) or (y <= 0).any()):
        raise ValueError('Finite feature matrices, >=40 rows, and positive Nx2 training targets required')
    if feature_names is None or len(feature_names) != x.shape[1] or len(set(feature_names)) != len(feature_names):
        raise ValueError('Unique matching feature_names required')
    if p['mechanism'] == 'control':
        pred, meta = main.fit_predict(p['main_recipe'], x, y, xe, seed=seed, feature_names=feature_names)
        meta.update(exact_main_control=True, adapter_recipe=p, main_source_sha256=MAIN_SHA256)
        return pred, meta
    names = p['main_recipe']['input_features']
    if any(n not in feature_names for n in names):
        raise ValueError('Missing selected feature')
    ids = [feature_names.index(n) for n in names]
    x, xe = x[:, ids], xe[:, ids]
    train_ids, stop_ids = _split(len(x), seed, p['main_recipe']['inner_fraction'])
    if len(train_ids) < 30:
        raise ValueError('Nested main needs >=30 residual inner training rows')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        _, inner = _stage(x[train_ids], y[train_ids], x[stop_ids], p, seed, train_ids, stop_y=y[stop_ids])
        values, final = _stage(x, y, xe, p, seed, np.arange(len(x)), fixed_epochs=inner['residual_selected_epochs'])
    pred = np.tile(np.median(y, 0), (len(xe), 1))
    fitted = np.tile(np.median(y, 0), (len(x), 1))
    main_pred, main_train = pred.copy(), fitted.copy()
    pred[:, [1]], fitted[:, [1]] = values, final.pop('training_predictions')
    main_pred[:, [1]] = final.pop('main_evaluation_predictions')
    main_train[:, [1]] = final.pop('main_training_predictions')
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise FloatingPointError('Invalid final prediction')
    final.update(recipe=p, seed=int(seed), family=p['family'], target_scope='time',
        inner=inner, inner_train_indices=train_ids.tolist(), inner_stop_indices=stop_ids.tolist(),
        train_predictions=fitted, main_eval_predictions=main_pred, main_train_predictions=main_train,
        evaluation_labels_used=False, evaluation_features_used_for_fitting=False,
        nested_main_selection=True, main_source_sha256=MAIN_SHA256,
        fit_count=6+(4*p['crossfit_folds'] if p['anchor_mode']=='crossfit' else 0),
        loss='raw_target_normalized_MAE', early_stopping='Residual inner-stop MAE; main independently nested on inner-fit rows; fresh full refit',
        runtime_seconds=time.perf_counter()-started, train_rows=len(x), evaluation_rows=len(xe))
    return pred, final
