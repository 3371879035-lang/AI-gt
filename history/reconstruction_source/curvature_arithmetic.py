"""Finite-difference evaluation orders used in the historical R16 code family."""
import numpy as np
from restored_curvature import RestoredCurvature
from rebuilt_modules import CORE


class ArithmeticCurvature(RestoredCurvature):
    def __init__(self, numerator_order='symmetric', amplitude_position='late'):
        self.numerator_order, self.amplitude_position = numerator_order, amplitude_position

    def raw(self, x):
        ref = self.reference; z = ref.coords(x)
        spout = (x.spout_no.to_numpy() == 2).astype(float)
        base = ref.design(z, spout, ref.p)[0]
        derivatives = []; step = .002
        for j in range(len(ref.kinds)):
            plus, minus = z.copy(), z.copy()
            plus[:, j] += step; minus[:, j] -= step
            upper = ref.design(plus, spout, ref.p)[0][:, j+2]
            lower = ref.design(minus, spout, ref.p)[0][:, j+2]
            middle = base[:, j+2]
            if self.amplitude_position == 'early':
                upper = upper*ref.c[j+2]; lower = lower*ref.c[j+2]; middle = middle*ref.c[j+2]
            if self.numerator_order == 'symmetric':
                numerator = upper+lower-2*middle
            elif self.numerator_order == 'left_associative':
                numerator = upper-2*middle+lower
            else:
                numerator = (upper-middle)+(lower-middle)
            derivative = numerator/(step*step)
            if self.amplitude_position == 'late':
                derivative *= ref.c[j+2]
            derivatives.append(derivative)
        derivative = np.column_stack(derivatives)
        core = np.clip(self.input_scale.transform(x[CORE]), -4, 4)
        quadratic = np.column_stack([core[:, i]*core[:, j] for i in range(12) for j in range(i, 12)])
        high = (derivative[:, :, None]*quadratic[:, None, :]).reshape(len(x), -1)
        low = np.c_[np.ones(len(x)), core, derivative,
                    (derivative[:, :, None]*core[:, None, :]).reshape(len(x), -1)]
        return high, low
