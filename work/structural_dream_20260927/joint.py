"""Independent-root joint prediction: shared/private versus separate trunks.

This is B phase one: direct supervised prediction, not an OOF residual model.
Only training rows select preprocessing and stopping; evaluation labels are not
an argument. Both targets train every model, regardless of deployment scope.
"""
from __future__ import annotations

import time
import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


DEFAULTS = dict(family='shared_private_joint', architecture='shared_private',
    width=24, rank=8, target='log', target_scope='iron',
    max_epochs=240, min_epochs=20, patience=30, batch_size=128,
    lr=.001, weight_decay=.003, inner_fraction=.2, early_stop_min_delta=1e-6)


def validate_recipe(recipe):
    if not isinstance(recipe, dict):
        raise ValueError('Recipe must be a dict')
    unknown = set(recipe)-set(DEFAULTS)
    if unknown:
        raise ValueError('Unsupported joint fields: '+','.join(sorted(unknown)))
    p = dict(DEFAULTS, **recipe)
    if p['family'] != 'shared_private_joint' or p['architecture'] not in ('shared_private', 'separate'):
        raise ValueError('Unknown family/architecture')
    if p['target'] not in ('raw', 'log') or p['target_scope'] not in ('iron', 'time', 'both'):
        raise ValueError('Invalid target/deployment scope')
    for k in ('width', 'rank', 'max_epochs', 'min_epochs', 'patience', 'batch_size'):
        if isinstance(p[k], bool) or not isinstance(p[k], (int, np.integer)):
            raise ValueError(k+' must be an integer')
        p[k] = int(p[k])
    if not (4 <= p['width'] <= 128 and 1 <= p['rank'] <= p['width']):
        raise ValueError('Invalid trunk width/rank')
    if not (1 <= p['max_epochs'] <= 800 and 0 <= p['min_epochs'] <= p['max_epochs'] and 1 <= p['patience'] <= 100):
        raise ValueError('Invalid stopping bounds')
    if not 8 <= p['batch_size'] <= 2048:
        raise ValueError('Invalid batch size')
    for k in ('lr', 'weight_decay', 'inner_fraction', 'early_stop_min_delta'):
        if isinstance(p[k], bool):
            raise ValueError(k+' must be numeric')
        p[k] = float(p[k])
        if not np.isfinite(p[k]):
            raise ValueError(k+' must be finite')
    if not (0 < p['lr'] <= .03 and 0 <= p['weight_decay'] <= 1 and .1 <= p['inner_fraction'] <= .4 and 0 <= p['early_stop_min_delta'] <= .01):
        raise ValueError('Invalid optimizer/stopping setting')
    return p


def _build_net(feature_count, p):
    import torch
    from torch import nn

    class Joint(nn.Module):
        def __init__(self):
            super().__init__()
            def trunk():
                return nn.Sequential(nn.Linear(feature_count, p['width']), nn.GELU(),
                    nn.Linear(p['width'], p['rank']), nn.GELU())
            self.shared = trunk() if p['architecture'] == 'shared_private' else None
            self.private = nn.ModuleList([trunk(), trunk()])
            head_dim = p['rank'] * (2 if self.shared is not None else 1)
            self.heads = nn.ModuleList([nn.Linear(head_dim, 1), nn.Linear(head_dim, 1)])
            for head in self.heads:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        def forward(self, x):
            shared = None if self.shared is None else self.shared(x)
            outputs = []
            for private, head in zip(self.private, self.heads):
                hidden = private(x)
                outputs.append(head(hidden if shared is None else torch.cat([shared, hidden], dim=1)))
            return torch.cat(outputs, dim=1)

    return Joint()


def _stage(x, y, xe, p, seed, *, stop_y=None, fixed_epochs=None):
    import torch
    torch.manual_seed(seed)
    mean, std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    transform = lambda v: np.clip((v-mean)/std, -12., 12.).astype(np.float32)
    a, ae = transform(x), transform(xe)
    coordinates = np.log(y) if p['target'] == 'log' else y
    center, scale = coordinates.mean(axis=0), np.maximum(coordinates.std(axis=0), 1e-6)
    denominator = np.maximum(y.mean(axis=0), 1e-6)
    net = _build_net(x.shape[1], p)
    tx, ty = torch.tensor(a), torch.tensor(y, dtype=torch.float32)
    tc, ts, td = [torch.tensor(z, dtype=torch.float32) for z in (center, scale, denominator)]

    def decode(value):
        raw = value*ts+tc
        return torch.exp(raw.clamp(-20., 20.)) if p['target'] == 'log' else raw

    def predict(values):
        net.eval()
        with torch.no_grad():
            return np.concatenate([decode(net(torch.tensor(values[k:k+p['batch_size']]))).numpy()
                for k in range(0, len(values), p['batch_size'])]).astype(float)

    optimizer = torch.optim.AdamW(net.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    rng = np.random.default_rng(seed)
    curve, best_epoch, stale = [], 0, 0
    best_loss = float('inf')
    if stop_y is not None:
        best_loss = float(np.mean(np.abs(predict(ae)-stop_y)/denominator))
        curve.append(dict(epoch=0, inner_stop_normalized_mae=best_loss))
    epochs = p['max_epochs'] if fixed_epochs is None else int(fixed_epochs)
    epoch = 0
    for epoch in range(1, epochs+1):
        net.train()
        order = rng.permutation(len(x))
        total = 0.
        for k in range(0, len(x), p['batch_size']):
            ix = order[k:k+p['batch_size']]
            loss = torch.mean(torch.abs(decode(net(tx[ix]))-ty[ix])/td)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if net.shared is None:
                for branch, head in zip(net.private, net.heads):
                    torch.nn.utils.clip_grad_norm_(list(branch.parameters())+list(head.parameters()), 5.)
            else:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach())*len(ix)
        if stop_y is not None:
            current = float(np.mean(np.abs(predict(ae)-stop_y)/denominator))
            curve.append(dict(epoch=epoch, inner_fit_normalized_mae=total/len(x), inner_stop_normalized_mae=current))
            if current < best_loss-p['early_stop_min_delta']:
                best_loss, best_epoch, stale = current, epoch, 0
            else:
                stale += 1
            if epoch >= p['min_epochs'] and stale >= p['patience']:
                break
    meta = dict(actual_epochs=epoch, total_parameters=sum(v.numel() for v in net.parameters()),
        shared_parameters=0 if net.shared is None else sum(v.numel() for v in net.shared.parameters()),
        private_parameters=[sum(v.numel() for v in branch.parameters()) for branch in net.private],
        head_parameters=[sum(v.numel() for v in head.parameters()) for head in net.heads],
        preprocessing_mean=mean.tolist(), preprocessing_scale=std.tolist(),
        target_mean=center.tolist(), target_scale=scale.tolist(), loss_scale=denominator.tolist(),
        optimization_steps=epoch*int(np.ceil(len(x)/p['batch_size'])))
    if stop_y is not None:
        meta.update(best_epochs=best_epoch, epochs_executed=epoch,
            best_inner_stop_normalized_mae=best_loss, curve=curve)
        return None, meta
    meta['train_predictions'] = predict(a)
    return predict(ae), meta


def fit_predict(recipe, X_train, y_train, X_eval, seed=260927, feature_names=None):
    import torch
    start = time.perf_counter()
    p = validate_recipe(recipe)
    x, y, xe = [np.asarray(v, float) for v in (X_train, y_train, X_eval)]
    if x.ndim != 2 or xe.ndim != 2 or x.shape[1] != xe.shape[1] or not x.shape[1] or y.shape != (len(x), 2) or len(x)<30 or len(xe)<1:
        raise ValueError('Matching feature matrices, >=30 training rows and Nx2 labels required')
    if not all(np.isfinite(v).all() for v in (x,y,xe)) or (y<=0).any():
        raise ValueError('Finite features and positive targets required')
    if feature_names is not None and (len(feature_names)!=x.shape[1] or len(set(feature_names))!=len(feature_names)):
        raise ValueError('Feature names must be unique and match columns')
    tr, va = train_test_split(np.arange(len(x)), test_size=p['inner_fraction'], random_state=int(seed), shuffle=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        _, inner = _stage(x[tr], y[tr], x[va], p, int(seed), stop_y=y[va])
        pred, meta = _stage(x, y, xe, p, int(seed), fixed_epochs=inner['best_epochs'])
    low, high = y.min(axis=0)*.2, y.max(axis=0)*5.
    if not np.isfinite(pred).all():
        raise FloatingPointError('Nonfinite output')
    clipped = int(np.sum((pred<low)|(pred>high)))
    pred = np.clip(pred, low, high)
    meta.update(recipe=p, seed=int(seed), inner=inner, inner_train_indices=tr.tolist(), inner_stop_indices=va.tolist(),
        feature_names=feature_names, train_rows=len(x), evaluation_rows=len(xe), input_dimensions=x.shape[1],
        evaluation_labels_used=False, fit_count=2, loss='raw_target_normalized_MAE', training_target_scope='both',
        target_scope=p['target_scope'], early_stopping='Both-target inner training split objective; fresh full-training refit',
        separate_structure_limit='Separate forward branches and branch-local gradient clipping; shared inner epoch selection can couple label-dependent final stopping, although fixed-epoch training is separable.',
        train_prediction_teacher='Direct fitted training predictions, not OOF',
        model_scope='B phase one: independent-root direct prediction, not residual or OOF calibration',
        prediction_bounds=[low.tolist(), high.tolist()], clipped_prediction_values=clipped,
        runtime_seconds=time.perf_counter()-start)
    return pred, meta
