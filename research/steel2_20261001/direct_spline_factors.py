"""Direct smooth duration functions with learned low-rank field interactions.

Unlike previous parent-residual splines, this models the duration function
itself. Numeric fields have train-fitted cubic spline bases, spout is nominal;
low-rank factors span all cross-field pairs. An attention-gated factor variant
conditions the pair contribution on current fields. No sequence is invented.
"""
from pathlib import Path
import copy
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import SplineTransformer


class FactorFunction(nn.Module):
    def __init__(self, fields, width, rank, attention):
        super().__init__()
        self.main = nn.Parameter(torch.zeros(fields, width))
        self.bias = nn.Parameter(torch.tensor(0.))
        self.rank = rank; self.attention = attention
        if rank:
            self.factors = nn.Parameter(torch.randn(fields, width, rank)*.01)
            if attention:
                self.query = nn.Parameter(torch.randn(rank)*.1)
                self.gate_scale = nn.Parameter(torch.tensor(.1))

    def forward(self, basis):
        main = (basis*self.main).sum((1, 2))+self.bias
        if not self.rank: return main
        token = torch.einsum('nfw,fwr->nfr', basis, self.factors)
        if self.attention:
            # Nominal/current-field tokens; there is no temporal order.
            context = token.mean(1)
            score = ((token*(context[:, None, :]+self.query)).sum(2)/np.sqrt(self.rank))*self.gate_scale
            gate = torch.softmax(score, dim=1)*basis.shape[1]
            token = token*gate[:, :, None]
        cross = .5*(token.sum(1).square()-token.square().sum(1)).sum(1)
        return main+cross


class DirectSplineFactors:
    def __init__(self, config, names, seed):
        self.config = dict(config); self.names = list(names); self.seed = int(seed)
        self.epochs = 0; self.mixture = 0.

    def fit_basis(self, x):
        self.transforms = []; self.means = []; self.widths = []
        for j, name in enumerate(self.names):
            col = x[:, [j]]
            if name == 'spout_no':
                levels = np.unique(col[:, 0]); state = ('nominal', levels)
                values = (col == levels[None, :]).astype(float)
            elif np.ptp(col) < 1e-8:
                state = ('constant', None); values = np.zeros((len(x), 1))
            else:
                spline = SplineTransformer(n_knots=5, degree=3, include_bias=False, knots='quantile', extrapolation='linear')
                values = spline.fit_transform(col); state = ('spline', spline)
            self.transforms.append(state); self.means.append(values.mean(0)); self.widths.append(values.shape[1])
        self.basis_width = max(self.widths)
        return self.basis(x)

    def basis(self, x):
        result = np.zeros((len(x), len(self.names), self.basis_width))
        for j, (kind, transform) in enumerate(self.transforms):
            col = x[:, [j]]
            if kind == 'nominal': values = (col == transform[None, :]).astype(float)
            elif kind == 'constant': values = np.zeros((len(x), 1))
            else: values = transform.transform(col)
            result[:, j, :self.widths[j]] = np.clip(values-self.means[j], -4, 4)
        return torch.tensor(result, dtype=torch.float32)

    def initialize(self, x, y):
        torch.set_num_threads(1); torch.manual_seed(self.seed)
        basis = self.fit_basis(x)
        self.log_origin = float(np.mean(np.log(y[:, 1])))
        self.unit = float(np.mean(y[:, 1])); self.clip = [float(y[:, 1].min()*.25), float(y[:, 1].max()*4)]
        self.net = FactorFunction(len(self.names), self.basis_width, self.config['rank'], self.config.get('attention', False))
        # Train-only additive ridge initialization; refit repeats this step.
        design = basis.numpy().reshape(len(x), -1)
        target = np.log(y[:, 1])-self.log_origin
        initial = np.linalg.solve(design.T@design+np.eye(design.shape[1])*3, design.T@target)
        with torch.no_grad(): self.net.main.copy_(torch.tensor(initial.reshape(self.net.main.shape), dtype=torch.float32))
        return basis

    def function(self, basis):
        return np.exp(self.log_origin+np.clip(self.net(basis).detach().numpy().astype(float), -1.5, 1.5))

    def predict(self, x, parent):
        out = np.asarray(parent, float).copy()
        if not self.mixture: return out
        with torch.no_grad(): function = self.function(self.basis(x))
        out[:, 1] = np.clip((1-self.mixture)*parent[:, 1]+self.mixture*function, *self.clip)
        return out

    def save(self, path):
        state = {k: v for k, v in self.__dict__.items() if k != 'net'}
        weights = {k: v.detach().numpy() for k, v in self.net.state_dict().items()} if hasattr(self, 'net') else None
        joblib.dump({'schema': 'direct_spline_factors_v1', 'state': state, 'weights': weights}, Path(path))

    @classmethod
    def load(cls, path):
        payload = joblib.load(path)
        if payload['schema'] != 'direct_spline_factors_v1': raise ValueError('Wrong schema')
        model = cls.__new__(cls); model.__dict__.update(payload['state'])
        if payload['weights'] is not None:
            model.net = FactorFunction(len(model.names), model.basis_width, model.config['rank'], model.config.get('attention', False))
            model.net.load_state_dict({k: torch.tensor(v) for k, v in payload['weights'].items()})
        return model


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None):
    if selected_settings is not None and selection_y is not None: raise ValueError('Outer query labels forbidden')
    if selected_settings is None and selection_y is None: raise ValueError('Internal selection labels required')
    model = DirectSplineFactors(config, names, seed); curves = []
    fixed = dict(selected_settings) if selected_settings is not None else {'epochs': 0, 'mixture': 0., 'rank': config['rank'], 'attention': config.get('attention', False)}
    if (fixed['rank'], fixed['attention']) != (config['rank'], config.get('attention', False)): raise ValueError('Frozen mechanism mismatch')
    maximum = fixed['epochs'] if selected_settings is not None else config.get('max_epochs', 1200)
    if not maximum:
        return {'model': model, 'prediction': model.predict(qx, qparent), 'train_prediction': model.predict(x, parent),
                'selected_settings': fixed, 'selected_iterations': 0, 'curves': curves}
    basis = model.initialize(x, y); query_basis = model.basis(qx)
    target = torch.tensor(y[:, 1]/model.unit, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=.002)
    best = float(np.mean(np.abs(qparent[:, 1]-selection_y[:, 1]))) if selection_y is not None else None
    best_state = None
    for epoch in range(1, maximum+1):
        callback(); logvalue = torch.clamp(model.net(basis), -1.5, 1.5)
        predicted = torch.exp(logvalue+model.log_origin)/model.unit
        # Function roughness and factor norm discourage fitting residual noise.
        roughness = (torch.diff(model.net.main, n=2, dim=1)).square().mean()
        penalty = .003*roughness+.0005*model.net.main.square().mean()
        if config['rank']: penalty = penalty+.001*model.net.factors.square().mean()
        loss = torch.mean(torch.abs(predicted-target))+penalty
        optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.net.parameters(), 2); optimizer.step()
        if epoch % 20 == 0 or epoch == maximum:
            with torch.no_grad():
                train_function = model.function(basis); query_function = model.function(query_basis)
            row = {'epoch': epoch, 'train_physical_time_mae': float(np.mean(np.abs(train_function-y[:, 1]))),
                   'train_loss': float(loss.detach()), 'rank': config['rank'], 'attention': config.get('attention', False)}
            if selection_y is not None:
                row['selection_mixtures'] = []
                for mixture in (.25, .5, 1.):
                    prediction = (1-mixture)*qparent[:, 1]+mixture*query_function
                    value = float(np.mean(np.abs(prediction-selection_y[:, 1])))
                    row['selection_mixtures'].append({'mixture': mixture, 'time_mae': value})
                    if value < best:
                        best = value; fixed.update(epochs=epoch, mixture=mixture)
                        best_state = copy.deepcopy(model.net.state_dict())
            curves.append(row)
    if selection_y is not None and best_state is not None: model.net.load_state_dict(best_state)
    model.epochs = fixed['epochs']; model.mixture = fixed['mixture']
    return {'model': model, 'prediction': model.predict(qx, qparent), 'train_prediction': model.predict(x, parent),
            'selected_settings': fixed, 'selected_iterations': fixed['epochs'], 'curves': curves}
