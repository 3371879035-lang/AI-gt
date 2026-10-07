"""Auxiliary field-Jacobian representation, fitted strictly inside each partition.

Two repeats of 3-fold training produce row-excluding teacher values/derivatives
for residual fitting. Queries use the six training-only teachers. These are
from-scratch auxiliary models, NOT the canonical T2 teacher or deployed weights.
The train/query averaging difference is disclosed, not claimed identical.
"""
from pathlib import Path
import copy
import hashlib
import joblib
import numpy as np
import torch
from torch import nn
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold


def auxiliary(width):
    return nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))


class AuxiliaryTeacher:
    def fit(self, x, y, seed, epochs, callback, categorical_index=None):
        torch.set_num_threads(1); torch.manual_seed(seed)
        self.location = np.median(x, 0)
        self.scale = np.maximum(np.quantile(x, .75, axis=0)-np.quantile(x, .25, axis=0), 1e-6)
        target = np.log(y); self.target_location = target.mean(0)
        self.target_scale = np.maximum(target.std(0), 1e-3)
        self.categorical_index = categorical_index
        self.category_levels = np.unique(x[:, categorical_index]) if categorical_index is not None else np.array([])
        self.net = auxiliary(x.shape[1]+len(self.category_levels))
        features = self.transform(torch.tensor(x, dtype=torch.float32))
        targets = torch.tensor((target-self.target_location)/self.target_scale, dtype=torch.float32)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=.002, weight_decay=.03)
        generator = np.random.default_rng(seed)
        for epoch in range(epochs):
            callback()
            for batch in np.array_split(generator.permutation(len(x)), max(1, int(np.ceil(len(x)/256)))):
                error = self.net(features[batch])-targets[batch]
                loss = nn.functional.smooth_l1_loss(error, torch.zeros_like(error), beta=.5)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        self.epochs = epochs
        return self

    def transform(self, raw):
        location = torch.tensor(self.location, dtype=torch.float32)
        scale = torch.tensor(self.scale, dtype=torch.float32)
        values = torch.clamp((raw-location)/scale, -6, 6)
        if self.categorical_index is not None:
            mask = torch.ones(len(self.location)); mask[self.categorical_index] = 0
            # Spout is nominal; unknown categories have all-zero train-fitted one-hot.
            values = values*mask
            levels = torch.tensor(self.category_levels, dtype=torch.float32)
            category = (raw[:, self.categorical_index, None] == levels[None, :]).float()
            values = torch.cat([values, category], dim=1)
        return values

    def evaluate(self, x, reference_scale):
        # Derivatives in common physical field coordinates, not hidden-unit coordinates.
        raw = torch.tensor(x, dtype=torch.float32, requires_grad=True)
        output = self.net(self.transform(raw))
        output = output*torch.tensor(self.target_scale, dtype=torch.float32)+torch.tensor(self.target_location, dtype=torch.float32)
        derivatives = [torch.autograd.grad(output[:, j].sum(), raw, retain_graph=True)[0].detach().numpy()*reference_scale for j in range(2)]
        return np.column_stack([output.detach().numpy(), *derivatives])

    def payload(self):
        return {**{k: v for k, v in self.__dict__.items() if k != 'net'},
                'weights': {k: v.detach().numpy() for k, v in self.net.state_dict().items()}}

    @classmethod
    def restore(cls, payload):
        obj = cls(); obj.__dict__.update({k: v for k, v in payload.items() if k != 'weights'})
        obj.net = auxiliary(len(obj.location)+len(obj.category_levels))
        obj.net.load_state_dict({k: torch.tensor(v) for k, v in payload['weights'].items()})
        return obj


class SensitivityResidual:
    def __init__(self, config, names, seed):
        self.config = dict(config); self.names = list(names); self.seed = int(seed); self.iterations = 0

    @staticmethod
    def raw(x, parent):
        return np.column_stack([x, np.log(parent), np.log(parent[:, 0]/parent[:, 1])])

    def prepare(self, x, y, parent, callback):
        self.unit = y.mean(0); self.clip = [y.min(0)*.25, y.max(0)*4]
        if not self.config['use_sensitivity']: return self.raw(x, parent)
        self.reference_scale = np.maximum(np.quantile(x, .75, axis=0)-np.quantile(x, .25, axis=0), 1e-6)
        oof = np.zeros((len(x), 2+2*x.shape[1])); counts = np.zeros(len(x))
        self.teachers = []; self.fit_manifest = []
        for repeat in range(2):
            for fold, (train, valid) in enumerate(KFold(3, shuffle=True, random_state=self.seed+repeat).split(x)):
                if np.intersect1d(train, valid).size: raise ValueError('Auxiliary OOF leakage')
                teacher = AuxiliaryTeacher().fit(x[train], y[train], self.seed+100*repeat+fold,
                                                self.config.get('teacher_epochs', 120), callback,
                                                self.names.index('spout_no') if 'spout_no' in self.names else None)
                oof[valid] += teacher.evaluate(x[valid], self.reference_scale); counts[valid] += 1
                self.teachers.append(teacher)
                self.fit_manifest.append({'repeat': repeat, 'fold': fold, 'train_count': len(train),
                    'valid_count': len(valid), 'fit_query_disjoint': True,
                    'training_partition_sha256': hashlib.sha256(train.tobytes()).hexdigest(),
                    'held_out_partition_sha256': hashlib.sha256(valid.tobytes()).hexdigest(),
                    'fixed_auxiliary_epochs': teacher.epochs, 'query_labels_used': False})
        if not np.all(counts == 2): raise ValueError('OOF coverage mismatch')
        self.oof_counts = counts
        return self.augment(x, parent, oof/counts[:, None])

    def augment(self, x, parent, function):
        return np.column_stack([self.raw(x, parent), function[:, :2]-np.log(parent), function[:, 2:]])

    def features(self, x, parent):
        if not self.config['use_sensitivity']: return self.raw(x, parent)
        function = np.mean([t.evaluate(x, self.reference_scale) for t in self.teachers], axis=0)
        return self.augment(x, parent, function)

    def predict_features(self, features, parent):
        if not self.iterations: return np.asarray(parent, float).copy()
        result = np.asarray(parent, float).copy()
        result[:, 1] += self.tree.predict(features, ntree_end=self.iterations)*self.unit[1]
        return np.clip(result, *self.clip)

    def predict(self, x, parent):
        if not self.iterations: return np.asarray(parent, float).copy()
        return self.predict_features(self.features(x, parent), parent)

    def save(self, path):
        state = {k: v for k, v in self.__dict__.items() if k != 'teachers'}
        joblib.dump({'schema': 'crossfit_sensitivity_v1', 'state': state,
                     'teachers': [t.payload() for t in getattr(self, 'teachers', [])]}, Path(path))

    @classmethod
    def load(cls, path):
        payload = joblib.load(path)
        if payload['schema'] != 'crossfit_sensitivity_v1': raise ValueError('Wrong schema')
        model = cls.__new__(cls); model.__dict__.update(payload['state'])
        model.teachers = [AuxiliaryTeacher.restore(t) for t in payload['teachers']]
        return model


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None):
    if selected_settings is not None and selection_y is not None: raise ValueError('Outer query labels forbidden')
    if selected_settings is None and selection_y is None: raise ValueError('Internal labels required')
    model = SensitivityResidual(config, names, seed); curves = []
    fixed = dict(selected_settings) if selected_settings is not None else {'epochs': 0, 'use_sensitivity': config['use_sensitivity']}
    if fixed['use_sensitivity'] != config['use_sensitivity']: raise ValueError('Frozen representation mismatch')
    maximum = fixed['epochs'] if selected_settings is not None else config.get('max_iterations', 400)
    if not maximum:
        return {'model': model, 'prediction': model.predict(qx, qparent), 'train_prediction': model.predict(x, parent),
                'selected_settings': fixed, 'selected_iterations': 0, 'curves': curves}
    features = model.prepare(x, y, parent, callback); query_features = model.features(qx, qparent)
    model.tree = CatBoostRegressor(iterations=maximum, depth=4, learning_rate=.025, loss_function='MAE',
                                  l2_leaf_reg=8, random_seed=seed, thread_count=1, allow_writing_files=False, verbose=False)
    callback(); model.tree.fit(features, (y[:, 1]-parent[:, 1])/model.unit[1]); callback()
    best = float(np.mean(np.abs(qparent[:, 1]-selection_y[:, 1]))) if selection_y is not None else None
    checkpoints = sorted(set([v for v in (50, 100, 200, maximum) if v <= maximum])) if selection_y is not None else [maximum]
    for iteration in checkpoints:
        model.iterations = iteration
        row = {'iterations': iteration, 'train_time_mae': float(np.mean(np.abs(model.predict_features(features, parent)[:, 1]-y[:, 1]))),
               'auxiliary_teacher_count': len(getattr(model, 'teachers', [])), 'teacher_fit_query_disjoint': True}
        if selection_y is not None:
            value = float(np.mean(np.abs(model.predict_features(query_features, qparent)[:, 1]-selection_y[:, 1])))
            row['internal_selection_time_mae'] = value
            if value < best: best = value; fixed['epochs'] = iteration
        curves.append(row)
    model.iterations = fixed['epochs']
    return {'model': model, 'prediction': model.predict_features(query_features, qparent),
            'train_prediction': model.predict_features(features, parent), 'selected_settings': fixed,
            'selected_iterations': fixed['epochs'], 'curves': curves}
