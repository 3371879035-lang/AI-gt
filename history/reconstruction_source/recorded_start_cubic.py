"""Select among label-trained starts using the historical training objectives."""
from whitened_cubic import WhitenedCubicPursuit


class RecordedStartCubic(WhitenedCubicPursuit):
    def __init__(self, recorded_objectives, **kwargs):
        super().__init__(**kwargs)
        self.recorded_objectives = recorded_objectives

    def choose_fit(self, fits, stage):
        scale = 1. if self.normalize_objective else self._stage_energy
        return min(fits, key=lambda fit:abs(fit.fun/scale-self.recorded_objectives[stage]))
