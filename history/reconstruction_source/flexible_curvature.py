"""Label-fitted curvature dictionaries for recovering the C17 implementation."""
from copy import deepcopy
import numpy as np
from sklearn.preprocessing import StandardScaler
from rebuilt_modules import CORE, fields, HierarchyCurvature


class FlexibleCurvature(HierarchyCurvature):
    def __setstate__(self, state):
        # Preserve the dictionaries serialized before this night's refinement added these fields.
        state.setdefault('lower_input_clip', 'match')
        state.setdefault('post_scaling', 'projected')
        state.setdefault('pre_high_center', True)
        state.setdefault('input_context_weight', 0.)
        state.setdefault('input_location', 'mean')
        state.setdefault('polynomial_terms', 'quadratic')
        self.__dict__.update(state)

    def __init__(self, lower_family='same', pre_high_clip=6., pre_low_clip=6.,
                 polynomial_centering='raw', lower_input_clip='match',
                 post_scaling='projected', pre_high_center=True,
                 input_context_weight=0., input_location='mean',
                 polynomial_terms='quadratic', **kwargs):
        super().__init__(**kwargs)
        self.lower_family = lower_family
        self.pre_high_clip, self.pre_low_clip = pre_high_clip, pre_low_clip
        self.polynomial_centering = polynomial_centering
        self.lower_input_clip, self.post_scaling = lower_input_clip, post_scaling
        self.pre_high_center = pre_high_center
        self.input_context_weight, self.input_location = input_context_weight, input_location
        self.polynomial_terms = polynomial_terms

    def raw_matrices(self, x):
        original_z = self.input_scale.transform(x[CORE])
        z = original_z
        if self.clip is not None:
            z = np.clip(z, -self.clip, self.clip)
        low_clip = self.clip if self.lower_input_clip == 'match' else self.lower_input_clip
        low_z = original_z if low_clip is None else np.clip(original_z, -low_clip, low_clip)
        pairs = [(i, j) for i in range(12) for j in range(i, 12)]
        quad = np.column_stack([z[:, i] * z[:, j] for i, j in pairs])
        if self.polynomial_centering == 'hermite':
            quad -= np.array([float(i == j) for i, j in pairs])[None, :]
        elif self.polynomial_centering in ['train_mean', 'standardized']:
            quad -= self.quadratic_mean
            if self.polynomial_centering == 'standardized':
                quad /= self.quadratic_scale
        if self.polynomial_terms == 'linear_quadratic':
            quad = np.c_[z, quad]
        elif self.polynomial_terms == 'full':
            quad = np.c_[np.ones(len(x)), z, quad]
        d = {order: self.response_fields(x, order) for order in range(3)}
        high = (d[2][:, :, None] * quad[:, None, :]).reshape(len(x), -1)
        low = [np.ones(len(x)), low_z]
        families = {
            'same': ([2], [2]),
            'first': ([1], [1]),
            'both': ([1, 2], [1, 2]),
            'mixed': ([1, 2], [1]),
            'responses': ([0, 1, 2], [0, 1, 2]),
            'response_same': ([0, 1, 2], [2]),
            'main_responses': ([0, 1, 2], [1, 2]),
        }
        orders, modulated = families[self.lower_family]
        low.extend(d[k] for k in orders)
        low.extend((d[k][:, :, None] * low_z[:, None, :]).reshape(len(x), -1)
                   for k in modulated)
        return high, np.column_stack(low)

    def response_fields(self, x, order):
        return fields(self.ref, x, order)

    def matrices(self, x):
        high, low = self.raw_matrices(x)
        high = self.high_scale.transform(high)
        lower = self.low_scale.transform(low[:, 1:])
        if self.pre_high_clip is not None:
            high = np.clip(high, -self.pre_high_clip, self.pre_high_clip)
        if self.pre_low_clip is not None:
            lower = np.clip(lower, -self.pre_low_clip, self.pre_low_clip)
        return high, [np.c_[np.ones(len(x)), lower]]

    def fit_design(self, x, reference, context=None):
        self.ref = deepcopy(reference)
        self.input_scale = StandardScaler().fit(x[CORE])
        if self.input_location == 'median':
            self.input_scale.mean_ = np.median(x[CORE].to_numpy(), axis=0)
        if self.input_context_weight:
            public = StandardScaler().fit(context[CORE])
            if self.input_location == 'median':
                public.mean_ = np.median(context[CORE].to_numpy(), axis=0)
            weight = self.input_context_weight
            self.input_scale.mean_ = (1-weight)*self.input_scale.mean_ + weight*public.mean_
            self.input_scale.scale_ = (1-weight)*self.input_scale.scale_ + weight*public.scale_
            self.input_scale.var_ = self.input_scale.scale_**2
        if self.polynomial_centering in ['train_mean', 'standardized']:
            z = self.input_scale.transform(x[CORE])
            if self.clip is not None:
                z = np.clip(z, -self.clip, self.clip)
            quadratic = np.column_stack([z[:, i] * z[:, j] for i in range(12) for j in range(i, 12)])
            self.quadratic_mean = quadratic.mean(0)
            self.quadratic_scale = np.maximum(quadratic.std(0), 1e-6)
        high, low = self.raw_matrices(x)
        self.high_scale = StandardScaler(with_mean=self.pre_high_center).fit(high)
        self.low_scale = StandardScaler().fit(low[:, 1:])
        high, lows = self.matrices(x)
        self.projection = [np.linalg.lstsq(lows[0], high, rcond=self.rcond)[0]]
        a = self.remainder(x)
        self.feature_mean = a.mean(0)
        self.scale = np.maximum((a if self.post_scaling == 'projected' else high).std(0), 1e-6)
        return self

    def fit(self, x, y, context, reference, p8, time_reference):
        self.fit_design(x, reference, context)
        a = self.design(x)
        residual = np.log(y / p8)
        r = residual[:, 0] - .38 * residual[:, 1] if self.signal == 'innovation' else residual[:, 0]
        r = r - r.mean()
        self.coef = np.linalg.solve(a.T @ a + self.alpha * np.eye(a.shape[1]), a.T @ r)
        self.diagnostics = dict(dimensions=a.shape[1], alpha=self.alpha,
                                input_clip=self.clip, lower_family=self.lower_family,
                                pre_high_clip=self.pre_high_clip, pre_low_clip=self.pre_low_clip,
                                polynomial_centering=self.polynomial_centering,
                                lower_input_clip=self.lower_input_clip, post_scaling=self.post_scaling,
                                pre_high_center=self.pre_high_center,
                                input_context_weight=self.input_context_weight, input_location=self.input_location,
                                polynomial_terms=self.polynomial_terms,
                                output_clip=self.output_clip, signal=self.signal)
        return self
