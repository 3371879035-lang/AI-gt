"""Frozen reconstruction implementation; numerical operations retained from the verified candidate."""
from rebuilt_modules import CubicPursuit


class TraceCubicPursuit(CubicPursuit):
    def __init__(self, projection_alpha=.01, penalize_intercept=True, start_layout='rows',
                 parameterization='unit', gradient_formula='projected', optimizer_memory=10,
                 numerical_step=None, **kwargs):
        super().__init__(**kwargs)
        self.projection_alpha = projection_alpha
        self.penalize_intercept = penalize_intercept
        self.start_layout = start_layout
        self.parameterization, self.gradient_formula = parameterization, gradient_formula
        self.optimizer_memory = optimizer_memory
        self.numerical_step = numerical_step

