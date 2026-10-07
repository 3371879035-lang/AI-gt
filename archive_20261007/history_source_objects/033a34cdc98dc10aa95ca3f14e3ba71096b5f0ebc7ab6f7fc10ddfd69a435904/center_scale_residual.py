"""Parent-anchored residual centers, with/without conditional Student-t scale.

This is a supervision change, not full-teacher compression. Query labels are
only accepted by the internal-selection entry point, never by outer refitting.
"""
from pathlib import Path
import copy
import joblib
import numpy as np
import torch
from torch import nn


def network(width):
    net = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 32),
                        nn.SiLU(), nn.Linear(32, 4))
    nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
    return net


class CenterScaleResidual:
    def __init__(self, config, names, seed):
        self.config = dict(config); self.names = list(names); self.seed = int(seed)
        self.epochs = 0

    @staticmethod
    def raw(x, parent):
        return np.column_stack([x, np.log(parent), np.log(parent[:, 0]/parent[:, 1])])

    def features(self, x, parent):
        return torch.tensor(np.clip((self.raw(x, parent)-self.location)/self.scale, -6, 6), dtype=torch.float32)

    def initialize(self, x, y, parent):
        torch.set_num_threads(1); torch.manual_seed(self.seed)
        raw = self.raw(x, parent)
        self.location = np.median(raw, 0)
        self.scale = np.maximum(np.quantile(raw, .75, axis=0)-np.quantile(raw, .25, axis=0), 1e-6)
        self.unit = y.mean(0)
        residual = (y-parent)/self.unit
        self.base_scale = np.maximum(np.std(residual, axis=0), .002)
        self.clip = [y.min(0)*.25, y.max(0)*4]
        self.net = network(raw.shape[1])
        return self

    def predict(self, x, parent):
        if not self.epochs: return np.asarray(parent, float).copy()
        with torch.no_grad():
            output = self.net(self.features(x, parent))
            center = (.1*torch.tanh(output[:, :2])).numpy()
        return np.clip(parent+center*self.unit, *self.clip)

    def conditional_scales(self, x, parent):
        with torch.no_grad():
            output = self.net(self.features(x, parent))
            return self.base_scale*np.exp(np.clip(output[:, 2:].numpy(), -2, 2))

    def save(self, path):
        state = {k: v for k, v in self.__dict__.items() if k != 'net'}
        weights = {k: v.detach().numpy() for k, v in self.net.state_dict().items()} if hasattr(self, 'net') else None
        joblib.dump({'schema': 'center_scale_residual_v1', 'state': state, 'weights': weights}, Path(path))

    @classmethod
    def load(cls, path):
        payload = joblib.load(path)
        if payload['schema'] != 'center_scale_residual_v1': raise ValueError('Wrong schema')
        model = cls.__new__(cls); model.__dict__.update(payload['state'])
        if payload['weights'] is not None:
            model.net = network(len(model.location))
            model.net.load_state_dict({k: torch.tensor(v) for k, v in payload['weights'].items()})
        return model


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None):
    if selected_settings is not None and selection_y is not None:
        raise ValueError('Outer query labels forbidden')
    if selected_settings is None and selection_y is None:
        raise ValueError('Internal selection labels required')
    model = CenterScaleResidual(config, names, seed)
    curves = []; weights = np.asarray(config.get('task_weights', [1, 1]))
    def objective(p, truth):
        return float(np.dot(np.abs(p-truth).sum(0)/np.abs(truth).sum(0), weights)/weights.sum())
    fixed = dict(selected_settings) if selected_settings is not None else {'epochs': 0, 'objective': config['objective']}
    if fixed.get('objective') != config['objective']: raise ValueError('Objective mismatch')
    maximum = fixed['epochs'] if selected_settings is not None else config.get('max_epochs', 160)
    if not maximum:
        return {'model': model, 'prediction': model.predict(qx, qparent), 'train_prediction': model.predict(x, parent),
                'selected_settings': fixed, 'selected_iterations': 0, 'curves': curves}
    model.initialize(x, y, parent)
    features = model.features(x, parent)
    residual = torch.tensor((y-parent)/model.unit, dtype=torch.float32)
    base = torch.tensor(model.base_scale, dtype=torch.float32)
    active = torch.tensor(weights, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.net.parameters(), lr=.001, weight_decay=.01)
    random = np.random.default_rng(seed)
    best = objective(qparent, selection_y) if selection_y is not None else None
    best_state = None
    for epoch in range(1, maximum+1):
        callback(); losses = []
        for batch in np.array_split(random.permutation(len(x)), max(1, int(np.ceil(len(x)/256)))):
            output = model.net(features[batch]); center = .1*torch.tanh(output[:, :2])
            error = residual[batch]-center
            if config['objective'] == 'student_t':
                logscale = torch.clamp(output[:, 2:], -2, 2)
                scale = base*torch.exp(logscale)
                # nu=4, train-only base scale. Center and scale jointly learned.
                terms = torch.log(scale)+2.5*torch.log1p((error/scale).square()/4)
                loss = (terms*active).sum(1).mean()/active.sum()
                loss = loss + .02*logscale.square().mean() + .005*(center/base).square().mean()
            else:
                # Direct competition-consistent physical LAD control.
                loss = (error.abs()*active).sum(1).mean()/active.sum()
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.net.parameters(), 2)
            optimizer.step(); losses.append(float(loss.detach()))
        model.epochs = epoch
        if epoch % 5 == 0 or epoch == maximum:
            row = {'epoch': epoch, 'objective': config['objective'], 'train_loss': float(np.mean(losses)),
                   'train_wmape': objective(model.predict(x, parent), y),
                   'mean_conditional_scale': model.conditional_scales(x, parent).mean(0).tolist()}
            if selection_y is not None:
                value = objective(model.predict(qx, qparent), selection_y)
                row['internal_selection_wmape'] = value
                if value < best:
                    best = value; fixed['epochs'] = epoch
                    best_state = copy.deepcopy(model.net.state_dict())
            curves.append(row)
    if selection_y is not None:
        model.epochs = fixed['epochs']
        if best_state is not None: model.net.load_state_dict(best_state)
    return {'model': model, 'prediction': model.predict(qx, qparent), 'train_prediction': model.predict(x, parent),
            'selected_settings': fixed, 'selected_iterations': fixed['epochs'], 'curves': curves}
