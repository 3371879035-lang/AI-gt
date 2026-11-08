"""Frozen reconstruction implementation; numerical operations retained from the verified candidate."""
from trace_cubic import TraceCubicPursuit


class WhitenedCubicPursuit(TraceCubicPursuit):
    def __init__(self, rotation_mode='symmetric', covariance_mode='raw_n', **kwargs):
        super().__init__(**kwargs)
        self.rotation_mode = rotation_mode
        self.covariance_mode = covariance_mode

