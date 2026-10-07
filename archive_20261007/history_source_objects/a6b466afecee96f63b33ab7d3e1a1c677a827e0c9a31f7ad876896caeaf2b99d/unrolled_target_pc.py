"""Train the joint inference trajectory against physical target error.

Earlier density/feature reconstruction losses lowered energy without improving
duration. Here K3 is inside the supervised graph: every update receives the
physical LAD gradient through the inference steps. Both target coordinates
remain unknown at prediction; the Iron output is kept at its parent value.
No query inputs or targets enter normalization, initialization or fitting.
"""
from pathlib import Path
import copy
import joblib
import numpy as np
import torch
from torch import nn


class TargetNetwork(nn.Module):
    def __init__(self, groups, attention):
        super().__init__(); self.groups = groups
        self.encoders = nn.ModuleList([nn.Sequential(nn.Linear(len(g), 16), nn.Tanh()) for g in groups])
        self.identity = nn.Parameter(torch.randn(len(groups), 16)*.01)
        self.attention = nn.MultiheadAttention(16, 2, batch_first=True, dropout=0.) if attention else None
        self.target = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 2))
        nn.init.zeros_(self.target[-1].weight); nn.init.zeros_(self.target[-1].bias)

    def encode(self, x):
        z = torch.stack([encoder(x[:, g]) for encoder, g in zip(self.encoders, self.groups)], 1)+self.identity
        if self.attention is not None:
            change, _ = self.attention(z, z, z, need_weights=False); z = z+change
        return z.mean(1)


class UnrolledTargetPC:
    def __init__(self, config, names, seed):
        self.config = dict(config); self.names = list(names); self.seed = int(seed); self.epochs = 0

    def raw(self, x):
        x = np.asarray(x, float)
        if self.spout is None: return x
        return np.column_stack([np.delete(x, self.spout, axis=1),
                                (x[:, self.spout, None] == self.levels[None, :]).astype(float)])

    def transform(self, x):
        return torch.tensor(np.clip((self.raw(x)-self.location)/self.scale, -5, 5), dtype=torch.float32)

    def initialize(self, x, y, parent):
        torch.set_num_threads(1); torch.manual_seed(self.seed)
        self.spout = self.names.index('spout_no') if 'spout_no' in self.names else None
        self.levels = np.unique(x[:, self.spout]) if self.spout is not None else np.array([])
        raw = self.raw(x); self.location = raw.mean(0); self.scale = np.maximum(raw.std(0), 1e-6)
        self.groups = [g.tolist() for g in np.array_split(np.arange(raw.shape[1]), min(6, raw.shape[1]))]
        self.residual_scale = np.maximum((y/parent-1).std(0), .005)
        self.mean_y = np.maximum(np.abs(y).mean(0), 1e-6)
        self.lower = y.min(0)*.25; self.upper = y.max(0)*4
        self.net = TargetNetwork(self.groups, self.config['attention'])
        return self.transform(x)

    def energy(self, state, target, anchor):
        predicted = self.net.target(state)
        return .5*(state-anchor).square().sum(1)+.5*(target-predicted).square().sum(1)+.05*target.square().sum(1)

    def infer(self, tx, steps=3, train_graph=False, diagnostics=False):
        with torch.enable_grad():
            anchor = self.net.encode(tx)
            if not train_graph: anchor = anchor.detach().requires_grad_(True)
            state = anchor; target = tx.new_zeros((len(tx), 2), requires_grad=True); trace = []
            for k in range(steps+1):
                energy = self.energy(state, target, anchor)
                if diagnostics:
                    trace.append({'step': k, 'energy': float(energy.detach().mean()),
                                  'latent_movement': float((state-anchor).detach().square().mean().sqrt()),
                                  'target_movement': float(target.detach().square().mean().sqrt())})
                if k == steps: break
                dh, dt = torch.autograd.grad(energy.sum(), (state, target), create_graph=train_graph)
                state = state-.1*dh; target = target-.4*dt
                if not train_graph:
                    state = state.detach().requires_grad_(True); target = target.detach().requires_grad_(True)
            return target if train_graph else target.detach(), trace

    def physical(self, coordinate, parent):
        out = np.asarray(parent, float)*(1+coordinate*self.residual_scale)
        out = np.clip(out, self.lower, self.upper); out[:, 0] = parent[:, 0]
        return out

    def predict_with_steps(self, x, parent, steps=None, diagnostics=False):
        if not self.epochs or steps == 0:
            out = np.asarray(parent, float).copy(); return (out, []) if diagnostics else out
        self.net.eval(); coordinate, trace = self.infer(self.transform(x), 3 if steps is None else int(steps), diagnostics=diagnostics)
        result = self.physical(coordinate.numpy(), parent)
        return (result, trace) if diagnostics else result

    def predict(self, x, parent):
        if not self.epochs: return np.asarray(parent, float).copy()
        if self.config['readout'] == 'unrolled': return self.predict_with_steps(x, parent)
        self.net.eval()
        with torch.no_grad(): coordinate = self.net.target(self.net.encode(self.transform(x))).numpy()
        return self.physical(coordinate, parent)

    def save(self, path):
        state = {k: v for k, v in self.__dict__.items() if k != 'net'}
        weights = {k: v.detach().numpy() for k, v in self.net.state_dict().items()} if hasattr(self, 'net') else None
        joblib.dump({'schema': 'unrolled_target_pc_v1', 'state': state, 'weights': weights}, Path(path))

    @classmethod
    def load(cls, path):
        data = joblib.load(path)
        if data['schema'] != 'unrolled_target_pc_v1': raise ValueError('Wrong inference checkpoint')
        model = cls.__new__(cls); model.__dict__.update(data['state'])
        if data['weights'] is not None:
            model.net = TargetNetwork(model.groups, model.config['attention'])
            model.net.load_state_dict({k: torch.tensor(v) for k, v in data['weights'].items()})
        return model


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None, model_class=UnrolledTargetPC):
    if selected_settings is not None and selection_y is not None: raise ValueError('Outer labels prohibited')
    if selected_settings is None and selection_y is None: raise ValueError('Internal selection required')
    fixed = dict(selected_settings) if selected_settings is not None else {'epochs': 0, 'attention': config['attention'], 'readout': config['readout']}
    if (fixed['attention'], fixed['readout']) != (config['attention'], config['readout']): raise ValueError('Frozen mechanism differs')
    maximum = fixed['epochs'] if selected_settings is not None else config.get('max_epochs', 160)
    model = model_class(config, names, seed); curves = []
    if maximum:
        tx = model.initialize(x, y, parent)
        py = torch.tensor(parent, dtype=torch.float32); ty = torch.tensor(y, dtype=torch.float32)
        scale = torch.tensor(model.residual_scale, dtype=torch.float32)
        denominator = torch.tensor(model.mean_y, dtype=torch.float32)
        optimizer = torch.optim.AdamW(model.net.parameters(), lr=.001, weight_decay=.02)
        random = np.random.default_rng(seed); best_state = None
        best = float(np.abs(qparent[:, 1]-selection_y[:, 1]).mean()) if selection_y is not None else None
        for epoch in range(1, maximum+1):
            callback(); model.net.train(); losses = []
            for batch in np.array_split(random.permutation(len(x)), max(1, int(np.ceil(len(x)/256)))):
                if config['readout'] == 'unrolled': coordinate, _ = model.infer(tx[batch], train_graph=True)
                else: coordinate = model.net.target(model.net.encode(tx[batch]))
                error = torch.abs(py[batch]*(1+coordinate*scale)-ty[batch])/denominator
                loss = error[:, 1].mean()+.25*error[:, 0].mean()
                optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.net.parameters(), 2.)
                optimizer.step(); losses.append(float(loss.detach()))
            model.epochs = epoch
            if epoch%10 == 0 or epoch == maximum:
                pred = model.predict(qx, qparent); tp = model.predict(x, parent)
                row = {'epoch': epoch, 'training_joint_physical_lad': float(np.mean(losses)),
                       'train_time_mae': float(abs(tp[:, 1]-y[:, 1]).mean()),
                       'inference_trajectory_receives_target_gradient': config['readout'] == 'unrolled',
                       'query_targets_used_for_fit': False}
                if selection_y is not None:
                    value = float(abs(pred[:, 1]-selection_y[:, 1]).mean()); row['internal_selection_time_mae'] = value
                    if value < best:
                        best = value; fixed['epochs'] = epoch; best_state = copy.deepcopy(model.net.state_dict())
                curves.append(row)
        model.epochs = fixed['epochs']
        if selection_y is not None and best_state is not None: model.net.load_state_dict(best_state)
    return {'model': model, 'prediction': model.predict(qx, qparent), 'train_prediction': model.predict(x, parent),
            'selected_settings': fixed, 'selected_iterations': fixed['epochs'], 'curves': curves}
