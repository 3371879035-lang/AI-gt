"""From-scratch BatchEnsemble inspired by TabM; no external model or data.

This is a small independent implementation, not an exact paper reproduction.
Every member has its own loss. Selection labels only choose a frozen epoch.
Reference: https://github.com/yandex-research/tabm (ICLR 2025).
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import copy
import math
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)


def _metric(y, p):
    w = np.abs(y - p).sum(0) / np.abs(y).sum(0)
    return {'wmape_iron': float(w[0]), 'wmape_time': float(w[1]),
            'score': float(100.0 - 50.0 * w.sum())}


class FitRepresentation:
    """All location, scales, bins and target units come exclusively from FIT."""
    def __init__(self, piecewise=False, bins=8):
        self.piecewise, self.bins = bool(piecewise), int(bins)

    def fit(self, x, y):
        self.center = np.mean(x, 0)
        self.scale = np.maximum(np.std(x, 0), 1e-6)
        self.units = np.mean(y, 0)
        self.log_offset = np.mean(np.log(y / self.units), 0)
        if self.piecewise:
            self.knots = np.quantile(x, np.linspace(0, 1, self.bins + 1), axis=0).T
            self.widths = np.maximum(np.diff(self.knots, axis=1), 1e-6 * self.scale[:, None])
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        if self.piecewise:
            # Cumulative piecewise coordinates preserve original field order.
            p = (x[:, :, None] - self.knots[None, :, :-1]) / self.widths[None, :, :]
            p = np.clip(p, 0., 1.).reshape(len(x), -1)
            return (2 * p - 1).astype(np.float32)
        return np.clip((x - self.center) / self.scale, -8, 8).astype(np.float32)


class SharedLinear(nn.Module):
    """W shared; per-member r/s/bias. This changes training, not seed averaging."""
    def __init__(self, n_in, n_out, members, first=False, chunks=1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_in, n_out))
        nn.init.kaiming_uniform_(self.weight.T, a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(members, n_in))
        self.s = nn.Parameter(torch.ones(members, n_out))
        self.bias = nn.Parameter(torch.zeros(members, n_out))
        if first and members > 1:
            # Diversity MUST precede feature mixing; all bins of one field
            # initially receive the same modulation.
            signs = torch.randint(0, 2, (members, n_in // chunks)) * 2 - 1
            with torch.no_grad():
                self.r.copy_(signs.repeat_interleave(chunks, dim=1))

    def forward(self, h):
        return torch.matmul(h * self.r[None], self.weight) * self.s[None] + self.bias[None]


class EnsembleNet(nn.Module):
    def __init__(self, rep, cfg):
        super().__init__()
        self.members = int(cfg.get('members', 8))
        width = int(cfg.get('width', 96))
        d_in = len(rep.center) * (rep.bins if rep.piecewise else 1)
        self.layer1 = SharedLinear(d_in, width, self.members, first=True,
                                   chunks=rep.bins if rep.piecewise else 1)
        self.layer2 = SharedLinear(width, width, self.members)
        self.head_weight = nn.Parameter(torch.randn(self.members, width, 2) * .01)
        self.head_bias = nn.Parameter(torch.zeros(self.members, 2))
        self.dropout = nn.Dropout(float(cfg.get('dropout', .05)))
        self.joint = cfg.get('coords', 'independent') == 'joint'
        self.raw_coupling = nn.Parameter(torch.tensor(0.)) if self.joint else None
        self.register_buffer('log_offset', torch.tensor(rep.log_offset, dtype=torch.float32))
        self.register_buffer('units', torch.tensor(rep.units, dtype=torch.float32))

    def forward(self, x):
        h = x[:, None, :].expand(-1, self.members, -1)
        h = self.dropout(nn.functional.silu(self.layer1(h)))
        h = self.dropout(nn.functional.silu(self.layer2(h)))
        latent = torch.einsum('bkd,kdc->bkc', h, self.head_weight) + self.head_bias[None]
        if self.joint:
            c = .9 * torch.tanh(self.raw_coupling)
            # Inference uses its own predicted Time. No observed current Time
            # can enter this coordinate decoder.
            latent = torch.stack((latent[..., 0] + c * latent[..., 1], latent[..., 1]), -1)
        logs = torch.clamp(latent + self.log_offset, -6, 6)
        return torch.exp(logs) * self.units


class TabMInspired:
    def __init__(self, cfg):
        self.cfg = dict(cfg)

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if x.ndim != 2 or y.shape != (len(x), 2) or len(x) < 2:
            raise ValueError('FIT must contain feature rows and two target columns')
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError('Finite FIT features and positive FIT targets required')
        if fixed is not None and int(fixed) < 0:
            raise ValueError('fixed epochs cannot be negative')
        self.rep = FitRepresentation(self.cfg.get('piecewise', False), self.cfg.get('bins', 8)).fit(x, y)
        self.net = EnsembleNet(self.rep, self.cfg)
        xx = torch.tensor(self.rep.transform(x))
        yy = torch.tensor(y, dtype=torch.float32)
        # fixed refit ignores selection completely, even preprocessing/query features.
        evaluation = None
        if fixed is None and selection is not None:
            sx, sy = map(np.asarray, selection)
            if sy.shape != (len(sx), 2) or not np.isfinite(sx).all() or not np.isfinite(sy).all() or np.any(sy <= 0):
                raise ValueError('Invalid selection arrays')
            evaluation = (sx, sy.astype(np.float64))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=float(self.cfg.get('lr', .002)),
                                      weight_decay=float(self.cfg.get('weight_decay', .0003)))
        epochs = int(fixed) if fixed is not None else int(self.cfg.get('max_steps', 250))
        batch = int(self.cfg.get('batch_size', 128))
        if epochs < 0 or batch <= 0:
            raise ValueError('Invalid epoch or batch count')
        best, chosen, best_state = -np.inf, 0, None
        curves = []

        def checkpoint(step, objective=None):
            nonlocal best, chosen, best_state
            p = self.predict(x)
            row = {'step': int(step), 'training': _metric(y, p),
                   'selection': None, 'member_spread': self.member_spread(x),
                   'training_objective': objective}
            if self.net.joint:
                row['coupling'] = float(.9 * torch.tanh(self.net.raw_coupling).detach())
            if evaluation is not None:
                row['selection'] = _metric(evaluation[1], self.predict(evaluation[0]))
                if row['selection']['score'] > best:
                    best = row['selection']['score']
                    chosen, best_state = step, copy.deepcopy(self.net.state_dict())
            curves.append(row)

        checkpoint(0)
        check_every = int(self.cfg.get('check_every', 5))
        for step in range(1, epochs + 1):
            self.net.train()
            losses = []
            for ids in np.array_split(rng.permutation(len(x)), max(1, math.ceil(len(x) / batch))):
                pred = self.net(xx[ids])
                error = (pred - yy[ids, None]) / self.net.units
                # A loss for EVERY member, followed by its mean. Averaging
                # predictions before loss would implement a different mechanism.
                if self.cfg.get('loss', 'mse') == 'mae':
                    objective = torch.sqrt(error.square() + .003 ** 2).mean()
                else:
                    objective = error.square().mean()
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.)
                optimizer.step()
                losses.append(float(objective.detach()))
            if step % check_every == 0 or step == epochs:
                checkpoint(step, float(np.mean(losses)))
        if evaluation is not None:
            self.net.load_state_dict(best_state)
        else:
            chosen = epochs
        self.selected_steps = int(chosen)
        self.net.eval()
        self.summary = {'steps': self.selected_steps, 'curves': curves,
                        'parameters': sum(p.numel() for p in self.net.parameters()),
                        'members': self.net.members, 'fit_rows': len(x),
                        'selection_labels_enter_optimizer': False,
                        'selection_used': evaluation is not None,
                        'source': 'from-scratch TabM-inspired BatchEnsemble',
                        'metric': _metric(y, self.predict(x))}
        return self.summary

    def member_predictions(self, x):
        self.net.eval()
        xx = self.rep.transform(x)
        pieces = []
        with torch.inference_mode():
            for start in range(0, len(xx), 512):
                pieces.append(self.net(torch.tensor(xx[start:start + 512])).numpy())
        if len(xx) == 0:
            return np.empty((0, self.net.members, 2), np.float64)
        return np.concatenate(pieces).astype(np.float64)

    def member_spread(self, x):
        p = self.member_predictions(x)
        return (np.std(p, axis=1).mean(0) / self.rep.units).tolist()

    def predict(self, x):
        p = self.member_predictions(x).mean(1)
        if p.shape != (len(x), 2) or not np.isfinite(p).all() or np.any(p <= 0):
            raise FloatingPointError('Invalid independent two-target prediction')
        return p


def create(cfg):
    return TabMInspired(cfg)


def suggested_configs():
    base = dict(max_steps=250, width=96, batch_size=128, dropout=.05, check_every=5)
    return [dict(base, id='TabM_single_control', members=1, coords='independent'),
            dict(base, id='TabM_shared_members', members=8, coords='independent'),
            dict(base, id='TabM_piecewise_members', members=8, piecewise=True, coords='independent'),
            dict(base, id='TabM_joint_coordinates', members=8, coords='joint')]
