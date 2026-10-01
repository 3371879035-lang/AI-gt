"""Joint-feature neighborhood functions and nominal-spout conditional functions.

Landmarks and bandwidth come only from training inputs. LAD targets are
training-partition OOF residuals. Query inputs never define the dictionary.
"""
import numpy as np
from scipy.spatial.distance import cdist
from orthogonal_residual import OrthogonalResidual, fit_predict as fit_functions


class KernelResidual(OrthogonalResidual):
    def fit_basis(self, x, parent):
        raw = self.raw(x, parent)
        self.location = np.median(raw, axis=0)
        self.scale = np.maximum(np.quantile(raw, .75, axis=0) - np.quantile(raw, .25, axis=0), 1e-6)
        values = np.clip((raw - self.location) / self.scale, -4, 4)
        rng = np.random.default_rng(self.config['_seed'])
        first = int(rng.integers(len(values)))
        chosen = [first]
        nearest = cdist(values, values[[first]], 'sqeuclidean')[:, 0]
        for _ in range(min(48, len(values)) - 1):
            nxt = int(np.argmax(nearest))
            if nearest[nxt] < 1e-12:
                break
            chosen.append(nxt)
            nearest = np.minimum(nearest, cdist(values, values[[nxt]], 'sqeuclidean')[:, 0])
        self.landmarks = values[chosen].copy()
        distances = cdist(self.landmarks, self.landmarks, 'sqeuclidean')
        self.bandwidth_sq = max(float(np.median(distances[distances > 0])), 1e-6)
        self.spout_index = self.names.index('spout_no') if 'spout_no' in self.names else None
        self.spout_values = np.unique(x[:, self.spout_index]) if self.spout_index is not None else np.array([])
        self.landmark_spouts = x[chosen, self.spout_index].copy() if self.spout_index is not None else None
        self.projection = np.empty((0, 0))
        return self.main(x, parent)

    def main(self, x, parent):
        values = np.clip((self.raw(x, parent) - self.location) / self.scale, -4, 4)
        kernel = np.exp(-cdist(values, self.landmarks, 'sqeuclidean') / self.bandwidth_sq)
        columns = [np.ones((len(x), 1)), kernel]
        if self.config.get('nominal_experts') and self.spout_index is not None:
            spouts = x[:, self.spout_index]
            columns.extend([(spouts[:, None] == self.spout_values[None, :]).astype(float),
                            kernel * (spouts[:, None] == self.landmark_spouts[None, :])])
        return np.column_stack(columns)

    def design(self, x, parent):
        return self.main(x, parent)


def fit_predict(config, x, y, parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None):
    return fit_functions({**config, '_seed': seed}, x, y, parent, qx, qparent,
                         names, seed, selection_y=selection_y,
                         selected_settings=selected_settings, callback=callback,
                         model_class=KernelResidual)
