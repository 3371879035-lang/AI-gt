"""Frozen stage-local training and physical WMAPE for mechanism experiments."""
import copy
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from model_common import Preprocessor, threads


class MechanismModel:
    network_class = None

    def __init__(self, net, config, prep, center, scale):
        self.net = net
        self.config = config
        self.prep = prep
        self.center = np.asarray(center)
        self.scale = np.asarray(scale)

    def physical_tensor(self, prediction):
        center = torch.as_tensor(self.center, dtype=prediction.dtype)
        scale = torch.as_tensor(self.scale, dtype=prediction.dtype)
        return torch.exp(center + scale * prediction.clamp(-8., 8.))

    def predict(self, x, parent=None):
        threads()
        self.net.eval()
        encoded = torch.from_numpy(self.prep.transform(x))
        outputs = []
        with torch.no_grad():
            for start in range(0, len(encoded), 128):
                p, _ = self.net(encoded[start:start + 128])
                outputs.append(self.physical_tensor(p).numpy())
        return np.concatenate(outputs).astype(float) if outputs else np.empty((0, 2))

    def save(self, path):
        torch.save(dict(schema=self.__class__.__name__, state=self.net.state_dict(),
            config=self.config, prep=self.prep.__dict__, center=self.center,
            scale=self.scale), path)

    @classmethod
    def load(cls, path):
        threads()
        value = torch.load(path, map_location='cpu', weights_only=False)
        if value['schema'] != cls.__name__:
            raise ValueError('Wrong mechanism schema')
        prep = Preprocessor.__new__(Preprocessor)
        prep.__dict__.update(value['prep'])
        net = cls.network_class(prep.output_dim, value['config'])
        net.load_state_dict(value['state'])
        return cls(net, value['config'], prep, value['center'], value['scale'])


@threadpool_limits.wrap(limits=1)
def fit_mechanism(model_class, defaults, config, x, y, parent, query_x,
                  query_parent, names, seed, selection_y=None,
                  selected_settings=None, callback=None):
    threads()
    if (selection_y is None) == (selected_settings is None):
        raise ValueError('Internal selection labels OR frozen settings required')
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    query_x = np.asarray(query_x, float)
    if y.shape != (len(x), 2) or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('Expected positive finite two-target fit labels')
    if len(x) < 3:
        raise ValueError('At least three fit rows required')
    c = {**defaults, **config}
    if selected_settings is not None:
        for key in defaults:
            if key in selected_settings:
                c[key] = selected_settings[key]
    epochs = int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0 <= epochs <= 260:
        raise ValueError('Epoch budget outside frozen contract')
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    prep = Preprocessor(x, names, int(c['n_bins']))
    tx = torch.from_numpy(prep.transform(x))
    log_y = np.log(y)
    center = np.median(log_y, axis=0)
    scale = np.maximum(log_y.std(axis=0), .001)
    ty = torch.from_numpy(y.astype('float32'))
    normalized = torch.from_numpy(((log_y-center)/scale).astype('float32'))
    denominators = torch.from_numpy(np.maximum(np.abs(y).mean(0), 1e-6).astype('float32'))
    net = model_class.network_class(prep.output_dim, c)
    nominal = np.where(np.isfinite(x[:,prep.cat_index]),x[:,prep.cat_index],prep.center[prep.cat_index])
    net.initialize_fit(tx, normalized, nominal, rng)
    model = model_class(net, c, prep, center, scale)
    optimizer = torch.optim.AdamW(net.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
    state = None
    best = float('inf')
    best_epoch = 0
    stale = 0
    curves = []
    if selection_y is not None:
        selection_y = np.asarray(selection_y, float)
        if selection_y.shape != (len(query_x), 2) or not np.isfinite(selection_y).all():
            raise ValueError('Invalid internal-selection labels')
        best = float((np.abs(model.predict(query_x)-selection_y).sum(0) /
                      np.abs(selection_y).sum(0)).mean())
        state = copy.deepcopy(net.state_dict())
        curves.append(dict(epoch=0, selection_wmape=best))
    for epoch in range(1, epochs+1):
        if callback:
            callback()
        net.train()
        order = rng.permutation(len(x))
        stats = []
        for start in range(0, len(x), int(c['batch_size'])):
            ix = order[start:start+int(c['batch_size'])]
            optimizer.zero_grad(set_to_none=True)
            loss, detail = net.fit_loss(model, tx, ty, normalized, denominators, ix)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite mechanism loss')
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
            stats.append(detail)
        row = dict(epoch=epoch, **{key:float(np.mean([s[key] for s in stats]))
                                  for key in stats[0]})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            row['mechanism'] = net.diagnostics(tx[:128])
        if selection_y is not None:
            value = float((np.abs(model.predict(query_x)-selection_y).sum(0) /
                           np.abs(selection_y).sum(0)).mean())
            row['selection_wmape'] = value
            if value < best - 1e-7:
                best = value
                best_epoch = epoch
                state = copy.deepcopy(net.state_dict())
                stale = 0
            else:
                stale += 1
        curves.append(row)
        if selection_y is not None and stale >= int(c['patience']):
            break
    if state is not None:
        net.load_state_dict(state)
    curves.append(dict(chosen_checkpoint_mechanism=net.diagnostics(tx[:128])))
    settings = {key:c[key] for key in defaults}
    settings.update(epochs=best_epoch if selection_y is not None else epochs,
        target_order=['Iron','Time'], current_fit_only=True, parent_used=False,
        fit_serve_same_function=True, query_labels_used_for_inference=False,
        architecture_inspired_not_exact_paper_reproduction=True)
    return dict(model=model, prediction=model.predict(query_x), train_prediction=model.predict(x),
                selected_settings=settings, curves=curves)
