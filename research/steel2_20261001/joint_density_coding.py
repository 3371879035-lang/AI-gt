"""Joint target density learned by noise contrast, with latent/target inference.

The energy's target dependence is supervised directly by official training
targets vs a train-fitted reference distribution. It does not reconstruct
irrelevant input fields or compress deployed teachers. Gaussian perturbations
are likelihood integration/training noise, not new observations or timestamps.
PC jointly updates an input-anchored latent and both unknown target coordinates.
A marginal-median control uses the identical density at the encoded latent.
"""
from pathlib import Path
import copy
import joblib
import numpy as np
import torch
from torch import nn


class DensityEnergy(nn.Module):
    def __init__(self, groups, attention):
        super().__init__(); self.groups = groups; self.use_attention = attention
        self.encoders = nn.ModuleList([nn.Sequential(nn.Linear(len(g), 8), nn.Tanh()) for g in groups])
        self.identity = nn.Parameter(torch.randn(len(groups), 8)*.01)
        if attention:
            self.attention = nn.MultiheadAttention(8, 2, batch_first=True, dropout=0.)
        self.score_head = nn.Sequential(nn.Linear(13, 24), nn.Tanh(), nn.Linear(24, 1))
        nn.init.zeros_(self.score_head[-1].weight); nn.init.zeros_(self.score_head[-1].bias)

    def encode(self, x):
        tokens = torch.stack([e(x[:, g]) for e, g in zip(self.encoders, self.groups)], 1)+self.identity
        if self.use_attention:
            mixed, _ = self.attention(tokens, tokens, tokens, need_weights=False)
            tokens = tokens+mixed
        return tokens.mean(1)

    def score(self, z, target):
        features = torch.cat([z, target, target.square(), (target[:, :1]*target[:, 1:])], 1)
        return self.score_head(features).squeeze(1)


class JointDensityCoding:
    def __init__(self, config, names, seed):
        self.config = dict(config); self.names = list(names); self.seed = int(seed); self.epochs = 0

    def raw(self, x):
        if self.spout_index is None: return np.asarray(x, float)
        numeric = np.delete(x, self.spout_index, axis=1)
        nominal = (x[:, self.spout_index, None] == self.spout_levels[None, :]).astype(float)
        return np.column_stack([numeric, nominal])

    def transform(self, x):
        return torch.tensor(np.clip((self.raw(x)-self.location)/self.scale, -5, 5), dtype=torch.float32)

    def initialize(self, x, y, parent):
        torch.set_num_threads(1); torch.manual_seed(self.seed)
        self.spout_index = self.names.index('spout_no') if 'spout_no' in self.names else None
        self.spout_levels = np.unique(x[:, self.spout_index]) if self.spout_index is not None else np.array([])
        raw = self.raw(x); self.location = raw.mean(0); self.scale = np.maximum(raw.std(0), 1e-6)
        self.groups = [g.tolist() for g in np.array_split(np.arange(raw.shape[1]), min(6, raw.shape[1]))]
        residual = y/parent-1
        self.target_location = np.median(residual, 0)
        self.target_scale = np.maximum(residual.std(0), .005)
        coordinate = (residual-self.target_location)/self.target_scale
        covariance = np.cov(coordinate.T)+np.eye(2)*.05
        self.covariance = covariance; self.inverse_covariance = np.linalg.inv(covariance)
        self.cholesky = np.linalg.cholesky(covariance)
        self.clip = [y.min(0)*.25, y.max(0)*4]
        self.net = DensityEnergy(self.groups, self.config['attention'])
        self.generator = torch.Generator().manual_seed(self.seed+71)
        return self.transform(x), torch.tensor(coordinate, dtype=torch.float32)

    def energy(self, z, target, anchor):
        inverse = target.new_tensor(self.inverse_covariance)
        gaussian = .5*(target*(target@inverse)).sum(1)
        anchored = .5*(z-anchor).square().sum(1)/.25
        return gaussian-self.net.score(z, target)+anchored

    def pc(self, tx, steps, diagnostics=False):
        with torch.enable_grad():
            anchor = self.net.encode(tx).detach()
            state = anchor.clone().requires_grad_(True)
            initial = np.broadcast_to(-self.target_location/self.target_scale, (len(tx), 2)).copy()
            target = torch.tensor(initial, dtype=torch.float32, requires_grad=True)
            trace = []
            for step in range(steps+1):
                energy = self.energy(state, target, anchor)
                if diagnostics:
                    trace.append({'step': step, 'energy': float(energy.detach().mean()),
                        'latent_movement': float((state-anchor).detach().square().mean().sqrt()),
                        'target_movement': float((target-target.new_tensor(initial)).detach().square().mean().sqrt())})
                if step == steps: break
                dz, dt = torch.autograd.grad(energy.sum(), (state, target))
                state = (state-.1*dz).detach().requires_grad_(True)
                target = (target-.2*dt).detach().requires_grad_(True)
            return target.detach().numpy(), trace

    def median(self, tx):
        grid = np.linspace(-4, 4, self.config.get('grid_points', 31))
        pairs = np.stack(np.meshgrid(grid, grid, indexing='ij'), -1).reshape(-1, 2)
        points = torch.tensor(pairs, dtype=torch.float32)
        prior = -.5*np.sum(pairs*(pairs@self.inverse_covariance), axis=1)
        result = []
        with torch.no_grad():
            anchor = self.net.encode(tx)
            for start in range(0, len(tx), 32):
                context = anchor[start:start+32]; n = len(context)
                repeated = context[:, None, :].expand(-1, len(pairs), -1).reshape(-1, 8)
                target = points[None, :, :].expand(n, -1, -1).reshape(-1, 2)
                logdensity = self.net.score(repeated, target).numpy().reshape(n, -1)+prior
                density = np.exp(logdensity-logdensity.max(1, keepdims=True)).reshape(n, len(grid), len(grid))
                # Product trapezoid weights; marginalize the unobserved other target.
                quadrature = np.ones(len(grid)); quadrature[[0, -1]] = .5
                density *= quadrature[None, :, None]*quadrature[None, None, :]
                medians = []
                for marginal in (density.sum(2), density.sum(1)):
                    cdf = np.cumsum(marginal, axis=1); cdf /= cdf[:, -1:]
                    # The mass at a grid point represents its midpoint cell.
                    center_cdf = cdf-.5*marginal/marginal.sum(1, keepdims=True)
                    medians.append(np.array([np.interp(.5, cc, grid) for cc in center_cdf]))
                result.append(np.column_stack(medians))
        return np.vstack(result)

    def physical(self, coordinate, parent):
        result = np.clip(parent*(1+self.target_location+coordinate*self.target_scale), *self.clip)
        if self.config.get('task_weights', [0, 1])[0] == 0: result[:, 0] = parent[:, 0]
        return result

    def predict_with_steps(self, x, parent, steps=None, diagnostics=False):
        if not self.epochs:
            out = np.asarray(parent, float).copy()
            return (out, []) if diagnostics else out
        self.net.eval(); k = self.config.get('pc_steps', 3) if steps is None else steps
        coordinate, trace = self.pc(self.transform(x), int(k), diagnostics)
        result = self.physical(coordinate, parent)
        # K0 is the exact parent, not a float32 round-off improvement.
        if k == 0: result = np.asarray(parent, float).copy()
        return (result, trace) if diagnostics else result

    def predict(self, x, parent):
        if not self.epochs: return np.asarray(parent, float).copy()
        self.net.eval()
        if self.config['readout'] == 'marginal_median': return self.physical(self.median(self.transform(x)), parent)
        return self.predict_with_steps(x, parent)

    def save(self, path):
        state = {k: v for k, v in self.__dict__.items() if k not in ('net', 'generator')}
        weights = {k: v.detach().numpy() for k, v in self.net.state_dict().items()} if hasattr(self, 'net') else None
        joblib.dump({'schema': 'joint_density_coding_v1', 'state': state, 'weights': weights}, Path(path))

    @classmethod
    def load(cls, path):
        payload = joblib.load(path)
        if payload['schema'] != 'joint_density_coding_v1': raise ValueError('Wrong schema')
        model = cls.__new__(cls); model.__dict__.update(payload['state'])
        if payload['weights'] is not None:
            model.net = DensityEnergy(model.groups, model.config['attention'])
            model.net.load_state_dict({k: torch.tensor(v) for k, v in payload['weights'].items()})
        return model


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None):
    if selected_settings is not None and selection_y is not None: raise ValueError('Outer query labels forbidden')
    if selected_settings is None and selection_y is None: raise ValueError('Internal selection labels required')
    model = JointDensityCoding(config, names, seed); curves = []
    fixed = dict(selected_settings) if selected_settings is not None else {'epochs': 0, 'attention': config['attention'], 'readout': config['readout']}
    if (fixed['attention'], fixed['readout']) != (config['attention'], config['readout']): raise ValueError('Frozen mechanism mismatch')
    maximum = fixed['epochs'] if selected_settings is not None else config.get('max_epochs', 200)
    if not maximum:
        return {'model': model, 'prediction': model.predict(qx, qparent), 'train_prediction': model.predict(x, parent),
                'selected_settings': fixed, 'selected_iterations': 0, 'curves': curves}
    tx, targets = model.initialize(x, y, parent)
    optimizer = torch.optim.AdamW(model.net.parameters(), lr=.001, weight_decay=.02)
    best = float(np.mean(abs(qparent[:, 1]-selection_y[:, 1]))) if selection_y is not None else None
    best_state = None
    cholesky = torch.tensor(model.cholesky, dtype=torch.float32)
    random = np.random.default_rng(seed)
    for epoch in range(1, maximum+1):
        callback(); model.net.train(); losses = []
        for batch in np.array_split(random.permutation(len(x)), max(1, int(np.ceil(len(x)/256)))):
            z = model.net.encode(tx[batch])
            noise = torch.randn((len(batch), 2), generator=model.generator)@cholesky.T
            positive = model.net.score(z, targets[batch]); negative = model.net.score(z, noise)
            loss = .5*(nn.functional.softplus(-positive).mean()+nn.functional.softplus(negative).mean())
            loss = loss+.01*(positive.square().mean()+negative.square().mean())
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.net.parameters(), 2)
            optimizer.step(); losses.append(float(loss.detach()))
        model.epochs = epoch
        if epoch % 10 == 0 or epoch == maximum:
            model.net.eval(); prediction = model.predict(qx, qparent)
            row = {'epoch': epoch, 'training_nce_loss': float(np.mean(losses)), 'readout': config['readout'],
                   'query_labels_used_for_fit': False}
            if selection_y is not None:
                value = float(np.mean(abs(prediction[:, 1]-selection_y[:, 1])))
                row['internal_selection_time_mae'] = value
                if value < best: best = value; fixed['epochs'] = epoch; best_state = copy.deepcopy(model.net.state_dict())
            curves.append(row)
    model.epochs = fixed['epochs']
    if selection_y is not None and best_state is not None: model.net.load_state_dict(best_state)
    return {'model': model, 'prediction': model.predict(qx, qparent), 'train_prediction': model.predict(x, parent),
            'selected_settings': fixed, 'selected_iterations': fixed['epochs'], 'curves': curves}
