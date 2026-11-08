"""Reconstructed R17 curvature convention, fitted only from training labels.

The settings were recovered by comparing report-derived implementations with
the retained output. This file is new source, not the missing historical file.
"""
from copy import deepcopy
import numpy as np
from sklearn.preprocessing import StandardScaler
from rebuilt_modules import CORE


class RestoredCurvature:
    def raw(self, x):
        ref = self.reference
        z = ref.coords(x)
        spout = (x.spout_no.to_numpy() == 2).astype(float)
        base = ref.design(z, spout, ref.p)[0]
        derivatives = []
        step = .002
        for j in range(len(ref.kinds)):
            plus, minus = z.copy(), z.copy()
            plus[:, j] += step; minus[:, j] -= step
            upper = ref.design(plus, spout, ref.p)[0][:, j+2]
            lower = ref.design(minus, spout, ref.p)[0][:, j+2]
            derivatives.append((upper+lower-2*base[:, j+2])/(step*step)*ref.c[j+2])
        derivative = np.column_stack(derivatives)
        core = np.clip(self.input_scale.transform(x[CORE]), -4, 4)
        quadratic = np.column_stack([core[:, i]*core[:, j] for i in range(12) for j in range(i, 12)])
        high = (derivative[:, :, None]*quadratic[:, None, :]).reshape(len(x), -1)
        low = np.c_[np.ones(len(x)), core, derivative,
                    (derivative[:, :, None]*core[:, None, :]).reshape(len(x), -1)]
        return high, low

    def remainder(self, x):
        high, low = self.raw(x)
        high = np.clip(self.high_scale.transform(high), -6, 6)
        return high-low@self.projection

    def design(self, x):
        return np.clip((self.remainder(x)-self.mean)/self.scale, -8, 8)

    def fit(self, x, y, context, reference, p8, time_reference):
        self.reference = deepcopy(reference)
        self.input_scale = StandardScaler().fit(x[CORE])
        high, low = self.raw(x)
        self.high_scale = StandardScaler().fit(high)
        high = np.clip(self.high_scale.transform(high), -6, 6)
        self.projection = np.linalg.solve(low.T@low+.1*np.eye(low.shape[1]), low.T@high)
        a = self.remainder(x)
        self.mean = a.mean(0)
        self.scale = np.maximum(a.std(0), 1e-6)
        a = self.design(x)
        residual = np.log(y[:, 0]/p8[:, 0]); residual -= residual.mean()
        self.coef = np.linalg.solve(a.T@a+100000*np.eye(a.shape[1]), a.T@residual)
        self.diagnostics = dict(dimensions=a.shape[1], finite_step=.002, finite_scheme='central',
                                derivative_coordinates='fitted reference coordinates', derivative_amplitudes=True,
                                core_clip=4., high_centered=True, high_clip=6., output_clip=8.,
                                lower_projection='ridge', lower_projection_alpha=.1,
                                lower_projection_penalizes_intercept=True, lower_features_scaled=False,
                                alpha=100000., residual='log iron residual of saved R8',
                                original_source_file_recovered=False)
        return self

    def predict(self, x):
        return self.design(x)@self.coef
