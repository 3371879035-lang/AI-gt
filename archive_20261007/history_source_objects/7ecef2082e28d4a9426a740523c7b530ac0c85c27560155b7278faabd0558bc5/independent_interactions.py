"""From-scratch joint physical-target regression with learned field interactions.

Parent predictions are accepted only for runner compatibility and never used.
Selection labels select an epoch, never gradients or preprocessing. Optional
masked feature reconstruction uses training rows alone.
"""
from pathlib import Path
import copy
import joblib
import numpy as np
import torch
from torch import nn


class InteractionNet(nn.Module):
    def __init__(self, fields, width, hidden):
        super().__init__()
        self.frequency = nn.Parameter(torch.randn(fields, width) * .4)
        self.phase = nn.Parameter(torch.randn(fields, width) * .1)
        self.linear = nn.Parameter(torch.randn(fields, width) * .2)
        self.identity = nn.Parameter(torch.randn(fields, width) * .05)
        pairs = torch.triu_indices(fields, fields, offset=1)
        self.register_buffer('pair_i', pairs[0]); self.register_buffer('pair_j', pairs[1])
        size = fields * width + pairs.shape[1] * width
        self.trunk = nn.Sequential(nn.Linear(size, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.shared = nn.Linear(hidden, 2)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1)) for _ in range(2)])
        self.decoder = nn.Linear(hidden, fields)

    def forward(self, x):
        tokens = torch.sin(x[:, :, None] * self.frequency + self.phase) + x[:, :, None] * self.linear + self.identity
        pairs = tokens[:, self.pair_i] * tokens[:, self.pair_j]
        hidden = self.trunk(torch.cat([tokens.flatten(1), pairs.flatten(1)], 1))
        output = self.shared(hidden) + torch.cat([head(hidden) for head in self.heads], 1)
        return output, self.decoder(hidden)


class IndependentInteractions:
    def __init__(self, config, names, seed):
        self.config = dict(config); self.names = list(names); self.seed = int(seed); self.epochs = 0

    def raw(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != 22 or not np.isfinite(x).all():
            raise ValueError('Expected finite matrix with all 22 official fields')
        if self.spout_index is None: return x
        return np.column_stack([np.delete(x, self.spout_index, 1), x[:, self.spout_index, None] == self.levels[None, :]])

    def transform(self, x):
        return torch.tensor(np.clip((self.raw(x) - self.location) / self.scale, -8, 8), dtype=torch.float32)

    def initialize(self, x, y):
        if len(self.names) != 22 or len(set(self.names)) != 22: raise ValueError('22 distinct field names required')
        torch.set_num_threads(1); torch.manual_seed(self.seed)
        self.spout_index = self.names.index('spout_no') if 'spout_no' in self.names else None
        self.levels = np.unique(np.asarray(x)[:, self.spout_index]) if self.spout_index is not None else np.array([])
        raw = self.raw(x); self.location = raw.mean(0); self.scale = np.maximum(raw.std(0), 1e-6)
        y = np.asarray(y, float)
        if y.shape != (len(x), 2) or not np.isfinite(y).all(): raise ValueError('Finite Iron+Time targets required')
        self.target_location = np.median(y, axis=0)
        self.target_scale = np.maximum(np.mean(np.abs(y), axis=0), 1e-6)
        self.net = InteractionNet(raw.shape[1], self.config['width'], self.config['hidden'])
        return self.transform(x), torch.tensor((y - self.target_location) / self.target_scale, dtype=torch.float32)

    def predict(self, x, parent=None):
        self.net.eval()
        with torch.no_grad(): coordinate = self.net(self.transform(x))[0].numpy()
        return coordinate.astype(float) * self.target_scale + self.target_location

    def save(self, path):
        state = {key: value for key, value in self.__dict__.items() if key != 'net'}
        weights = {key: value.detach().cpu().numpy() for key, value in self.net.state_dict().items()}
        joblib.dump({'schema': 'independent_interactions_v1', 'state': state, 'weights': weights}, Path(path))

    @classmethod
    def load(cls, path):
        payload = joblib.load(path)
        if payload['schema'] != 'independent_interactions_v1': raise ValueError('Wrong schema')
        model = cls.__new__(cls); model.__dict__.update(payload['state'])
        torch.set_num_threads(1)
        model.net = InteractionNet(len(model.location), model.config['width'], model.config['hidden'])
        model.net.load_state_dict({key: torch.tensor(value) for key, value in payload['weights'].items()})
        return model


def fit_predict(config, x, y, parent, query_x, query_parent, names, seed,
                selection_y=None, selected_settings=None, callback=None):
    if (selection_y is None) == (selected_settings is None):
        raise ValueError('Provide internal selection labels OR fixed refit settings')
    cfg = {'width': 4, 'hidden': 64, 'lr': .002, 'weight_decay': .001,
           'batch_size': 128, 'aux_weight': 0., 'mask_probability': .25, 'max_epochs': 200}
    cfg.update(config)
    if selected_settings is not None:
        for key, value in selected_settings['mechanism'].items():
            if cfg[key] != value: raise ValueError('Frozen mechanism mismatch: ' + key)
        maximum = int(selected_settings['epochs'])
    else: maximum = int(cfg['max_epochs'])
    if not 1 <= maximum <= 200: raise ValueError('epochs must be in 1..200')
    if cfg['hidden'] < 2 or cfg['width'] < 1 or not 0 < cfg['mask_probability'] < 1 or cfg['aux_weight'] < 0:
        raise ValueError('Invalid mechanism settings')
    model = IndependentInteractions(cfg, names, seed)
    tx, target = model.initialize(x, y)
    if selection_y is not None:
        selection_y = np.asarray(selection_y, float)
        if selection_y.shape != (len(query_x), 2) or not np.isfinite(selection_y).all(): raise ValueError('Invalid internal selection targets')
    optimizer = torch.optim.AdamW(model.net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    rng = np.random.default_rng(seed); generator = torch.Generator().manual_seed(seed + 29)
    best = float('inf'); best_state = None; best_epoch = maximum; curves = []
    for epoch in range(1, maximum + 1):
        if callback is not None: callback()
        model.net.train(); losses = []; aux_losses = []
        for batch in np.array_split(rng.permutation(len(x)), max(1, int(np.ceil(len(x) / cfg['batch_size'])))):
            output, _ = model.net(tx[batch]); supervised = (output - target[batch]).abs().mean()
            aux = output.new_tensor(0.)
            if cfg['aux_weight']:
                mask = torch.rand(tx[batch].shape, generator=generator) < cfg['mask_probability']
                _, reconstructed = model.net(tx[batch].masked_fill(mask, 0.))
                aux = ((reconstructed - tx[batch]).square() * mask).sum() / mask.sum().clamp_min(1)
            loss = supervised + cfg['aux_weight'] * aux
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.net.parameters(), 5.); optimizer.step()
            losses.append(float(supervised.detach())); aux_losses.append(float(aux.detach()))
        row = {'epoch': epoch, 'train_normalized_joint_mae': float(np.mean(np.abs(model.predict(x)-y) / model.target_scale)),
               'batch_supervised_loss': float(np.mean(losses)), 'masked_reconstruction_loss': float(np.mean(aux_losses))}
        if selection_y is not None:
            mae = np.mean(np.abs(model.predict(query_x) - selection_y), axis=0)
            value = float(np.mean(mae / model.target_scale))
            row.update(selection_normalized_joint_mae=value, selection_iron_mae=float(mae[0]), selection_time_mae=float(mae[1]))
            if value < best:
                best = value; best_epoch = epoch; best_state = copy.deepcopy(model.net.state_dict())
        curves.append(row)
    if best_state is not None: model.net.load_state_dict(best_state)
    model.epochs = best_epoch
    mechanism = {key: cfg[key] for key in cfg if key != 'max_epochs'}
    settings = {'epochs': best_epoch, 'mechanism': mechanism, 'parent_independent': True, 'objective': 'mean_two_target_MAE_div_train_mean_abs_target'}
    return {'model': model, 'prediction': model.predict(query_x), 'train_prediction': model.predict(x),
            'selected_settings': settings, 'selected_iterations': best_epoch, 'curves': curves}
