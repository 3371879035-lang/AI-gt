"""Fit-local multi-expert body/head joint training on final physical Time MAE.

Manifest: {selection:{entries:[...]}, refit:{entries:[...]}} or warm_entries.
Each entry binds checkpoint, metadata and distribution source with SHA256 and
has a physical composition coefficient. Metadata must contain ordered fit_idx.
config.fit_idx and query_idx are mandatory global row IDs, never local positions.
The supplied parent is the existing prediction; initial delta is exactly zero.
"""
from pathlib import Path
import copy
import hashlib
import json
import types
import joblib
import numpy as np
import torch
from torch import nn


def _verified(entry, kind):
    path = Path(entry[kind + '_path'])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry[kind + '_sha256']:
        raise ValueError(kind + ' hash mismatch')
    return data


def _validate_scope(config, entries, nfit, nquery):
    fit, query = config.get('fit_idx'), config.get('query_idx')
    if fit is None or query is None:
        raise ValueError('Explicit fit_idx/query_idx required')
    if len(fit) != nfit or len(query) != nquery or len(set(fit)) != nfit or len(set(query)) != nquery:
        raise ValueError('Invalid row identity lists')
    if set(fit) & set(query):
        raise ValueError('query overlaps fit')
    if len(entries) < 7:
        raise ValueError('At least seven independently fitted expert entries required')
    if len({e['checkpoint_sha256'] for e in entries}) != len(entries):
        raise ValueError('Duplicate expert checkpoint')
    for entry in entries:
        meta = json.loads(_verified(entry, 'metadata'))
        if meta.get('fit_idx') != list(fit):
            raise ValueError('Warm expert ordered fit_idx mismatch')
        if meta.get('fitted_full_data_model_loaded', False) or meta.get('query_target_fields', False):
            raise ValueError('Deployment/query-contaminated weights forbidden')
        if meta.get('evaluation_labels_used') is True or meta.get('fit_labels_only') is False:
            raise ValueError('Evaluation labels or nonlocal fit forbidden')
        if not (meta.get('fit_labels_only') is True or meta.get('evaluation_labels_used') is False):
            raise ValueError('Missing fit-label-only provenance')
        for key, expected in [('source_sha256', entry['source_sha256']),
                              ('weights_sha256', entry['checkpoint_sha256'])]:
            if key in meta and meta[key] != expected:
                raise ValueError('Metadata ' + key + ' binding mismatch')
        coefficient = float(entry['coefficient'])
        if not np.isfinite(coefficient) or coefficient == 0:
            raise ValueError('Finite nonzero composition coefficient required')


class JointNetwork(nn.Module):
    def __init__(self, checkpoints, sources, names, coefficients, seed, freeze_bodies=False):
        super().__init__()
        self.experts = nn.ModuleList()
        self.columns = []
        self.centers, self.scales = [], []
        for checkpoint, source in zip(checkpoints, sources):
            module = types.ModuleType('_fit_local_distribution')
            exec(compile(source, '<sealed_distribution_source>', 'exec'), module.__dict__)
            recipe = module.validate_recipe(checkpoint['recipe'])
            if checkpoint['cols'] != [1] or recipe['mode'] not in ('median_mae', 'auxiliary_quantiles'):
                raise ValueError('Expected median/quantile Time expert')
            columns = [names.index(n) for n in recipe['input_features']]
            expert = module._model(len(columns), np.ones((2, 2)), [1], recipe, checkpoint['seed'])
            expert.load_state_dict(checkpoint['state_dict'])
            # Auxiliary quantile heads are outside the final median objective.
            # Keep their original parameters explicitly frozen, while updating
            # the shared body and median head of every expert.
            for head_name in ('lower_gap_head', 'upper_gap_head'):
                if hasattr(expert, head_name):
                    for parameter in getattr(expert, head_name).parameters():
                        parameter.requires_grad_(False)
            if freeze_bodies:
                for parameter in expert.backbone.parameters():
                    parameter.requires_grad_(False)
            self.experts.append(expert)
            self.columns.append(columns)
            self.centers.append(np.asarray(checkpoint['center']))
            self.scales.append(np.asarray(checkpoint['scale']))
            if (self.scales[-1] <= 0).any():
                raise ValueError('Invalid original expert preprocessing')
        self.register_buffer('coefficients', torch.tensor(coefficients, dtype=torch.float64))
        torch.manual_seed(seed)
        # All expert predictions enter a new unrestricted cross-expert mechanism.
        # Zero final head preserves original predictions and opens joint gradients
        # through hidden coupling layers after its first optimization update.
        self.coupling = nn.Sequential(nn.Linear(len(checkpoints), 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.coupling[-1].weight)
        nn.init.zeros_(self.coupling[-1].bias)

    def inputs(self, x):
        return [torch.tensor((x[:, cols] - center) / scale, dtype=torch.float32)
                for cols, center, scale in zip(self.columns, self.centers, self.scales)]

    def values(self, inputs):
        outputs = []
        for expert, values in zip(self.experts, inputs):
            output = expert(values)
            if output.ndim == 3:
                if output.shape[1:] != (1, 3):
                    raise ValueError('Invalid quantile Time output shape')
                output = output[:, :, 1]
            if output.ndim != 2 or output.shape[1] != 1:
                raise ValueError('Invalid median Time output shape')
            outputs.append(output)
        return torch.cat(outputs, dim=1)

    def delta(self, inputs, anchor, scale):
        values = self.values(inputs)
        # Use float64 physical aggregation, including negative lineage coefficients.
        base = ((values.double() - anchor.double()) * self.coefficients).sum(1)
        return base + self.coupling(values / scale).squeeze(1).double() * scale


class JointExperts:
    def __init__(self, config, names, seed, checkpoints, sources):
        self.config = copy.deepcopy(config)
        self.names = list(names)
        self.seed = int(seed)
        self.checkpoints = checkpoints
        self.sources = sources
        self.epochs = 0
        self.construct()

    def construct(self):
        torch.set_num_threads(1)
        self.network = JointNetwork(self.checkpoints, self.sources, self.names,
            self.config['coefficients'], self.seed, self.config.get('freeze_bodies', False))
        self.anchor_network = copy.deepcopy(self.network).eval()
        for parameter in self.anchor_network.parameters():
            parameter.requires_grad_(False)

    def predict(self, x, parent):
        out = np.asarray(parent, dtype=np.float64).copy()
        if self.epochs == 0:
            return out
        self.network.eval()
        with torch.no_grad():
            inputs = self.network.inputs(np.asarray(x, dtype=float))
            anchor = self.anchor_network.values(inputs)
            out[:, 1] += self.network.delta(inputs, anchor, self.loss_scale).numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError('Nonfinite joint prediction')
        return out

    def save(self, path):
        state = {k: v for k, v in self.__dict__.items() if k not in ('network', 'anchor_network')}
        joblib.dump({'schema': 'joint_experts_v1', 'state': state,
                     'weights': {k: v.detach().numpy() for k, v in self.network.state_dict().items()}}, path)

    @classmethod
    def load(cls, path):
        data = joblib.load(path)
        if data['schema'] != 'joint_experts_v1':
            raise ValueError('Wrong joint schema')
        model = cls.__new__(cls)
        model.__dict__.update(data['state'])
        model.construct()
        model.network.load_state_dict({k: torch.tensor(v) for k, v in data['weights'].items()})
        return model


def fit_predict(config, x, y, parent, query_x, query_parent, names, seed,
                selection_y=None, selected_settings=None, callback=None):
    if (selection_y is None) == (selected_settings is None):
        raise ValueError('Supply internal selection labels OR fixed refit settings')
    callback = callback or (lambda: None)
    x, y, parent, query_x, query_parent = [np.asarray(a, dtype=float) for a in
                                         (x, y, parent, query_x, query_parent)]
    if y.shape != (len(x), 2) or parent.shape != y.shape or query_parent.shape != (len(query_x), 2):
        raise ValueError('Expected Nx2 targets/parents')
    if x.ndim != 2 or query_x.shape[1] != x.shape[1] or len(names) != x.shape[1] or len(set(names)) != len(names):
        raise ValueError('Feature names/width mismatch')
    if not all(np.isfinite(a).all() for a in (x, y, parent, query_x, query_parent)) or (y[:, 1] <= 0).any():
        raise ValueError('Finite data and positive Time required')
    stage = 'selection' if selected_settings is None else 'refit'
    entries = config.get('warm_entries')
    if entries is None:
        manifest = json.loads(Path(config['warm_manifest_path']).read_text('utf-8'))
        entries = manifest[stage]['entries']
    if config.get('deployment_only', False):
        if selection_y is not None or selected_settings is None:
            raise ValueError('Full deployment cannot perform held-out selection')
        from deployment_scope import validate_full_refit
        validate_full_refit(config, entries, len(x), len(query_x))
    else:
        _validate_scope(config, entries, len(x), len(query_x))
    checkpoints, sources = [], []
    for entry in entries:
        _verified(entry, 'checkpoint')
        checkpoints.append(torch.load(entry['checkpoint_path'], map_location='cpu', weights_only=True))
        sources.append(_verified(entry, 'source').decode('utf-8-sig'))
    run_config = copy.deepcopy(config)
    run_config['coefficients'] = [float(e['coefficient']) for e in entries]
    maximum = int(config.get('max_epochs', 150)) if selected_settings is None else int(selected_settings['epochs'])
    if not 0 <= maximum <= 150:
        raise ValueError('Epoch cap is 150')
    batch_size = config.get('batch_size', 128)
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError('Positive integer batch_size required')
    learning_rate, weight_decay = float(config.get('learning_rate', .0003)), float(config.get('weight_decay', 0.))
    if not np.isfinite(learning_rate) or learning_rate <= 0 or not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('Invalid optimizer settings')
    mechanism = {'freeze_bodies': bool(config.get('freeze_bodies', False)), 'experts': len(entries), 'objective': config.get('objective','pooled')}
    if selected_settings is not None and any(selected_settings.get(k) != v for k, v in mechanism.items()):
        raise ValueError('Refit mechanism differs from selected mechanism')
    model = JointExperts(run_config, names, seed, checkpoints, sources)
    model.loss_scale = float(y[:, 1].mean())
    inputs = model.network.inputs(x)
    with torch.no_grad():
        anchor = model.anchor_network.values(inputs)
    truth = torch.tensor(y[:, 1], dtype=torch.float64)
    baseline = torch.tensor(parent[:, 1], dtype=torch.float64)
    if selection_y is not None:
        selection_y = np.asarray(selection_y, dtype=float)
        if selection_y.shape != query_parent.shape or not np.isfinite(selection_y).all():
            raise ValueError('Invalid internal selection targets')
    curves = [{'epoch': 0, 'train_time_mae': float(abs(parent[:, 1] - y[:, 1]).mean()),
               'selection_time_mae': float(abs(query_parent[:, 1] - selection_y[:, 1]).mean()) if selection_y is not None else None}]
    optimizer = torch.optim.AdamW([p for p in model.network.parameters() if p.requires_grad],
                                 lr=learning_rate, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    best = curves[0]['selection_time_mae'] if selection_y is not None else float('inf')
    best_state = copy.deepcopy(model.network.state_dict()) if selection_y is not None else None
    best_epoch = 0
    bag = torch.tensor(rng.random((len(x),len(entries))) < .8, dtype=torch.float64)
    if mechanism['objective'] != 'pooled':
        for parameter in model.network.coupling.parameters(): parameter.requires_grad_(False)
    for epoch in range(1, maximum + 1):
        callback()
        model.network.train()
        for start in range(0, len(x), batch_size):
            if start == 0:
                order = rng.permutation(len(x))
            ids = order[start:start + batch_size]
            predicted = baseline[ids] + model.network.delta([a[ids] for a in inputs], anchor[ids], model.loss_scale)
            if mechanism['objective']=='pooled':
                loss = abs(predicted - truth[ids]).mean() / model.loss_scale
            else:
                values=model.network.values([a[ids] for a in inputs]).double()
                mask=bag[ids] if mechanism['objective']=='bootstrap_members' else torch.ones_like(values)
                loss=member_absolute_loss(values,truth[ids],mask)/model.loss_scale
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite joint objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.network.parameters(), 5.)
            optimizer.step()
        model.epochs = epoch
        row = {'epoch': epoch, 'train_time_mae': float(abs(model.predict(x, parent)[:, 1] - y[:, 1]).mean())}
        if selection_y is not None:
            value = float(abs(model.predict(query_x, query_parent)[:, 1] - selection_y[:, 1]).mean())
            row['selection_time_mae'] = value
            if value < best:
                best, best_epoch = value, epoch
                best_state = copy.deepcopy(model.network.state_dict())
        curves.append(row)
    if selection_y is not None and best_state is not None:
        model.network.load_state_dict(best_state)
        model.epochs = best_epoch
    settings = {'epochs': model.epochs, **mechanism}
    return {'model': model, 'prediction': model.predict(query_x, query_parent),
            'train_prediction': model.predict(x, parent), 'selected_settings': settings,
            'selected_iterations': model.epochs, 'curves': curves}


def member_absolute_loss(values,truth,mask):
    return (((values-truth[:,None]).abs()*mask).sum(0)/mask.sum(0).clamp_min(1)).mean()
