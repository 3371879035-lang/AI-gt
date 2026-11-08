"""Train an equal average of ICA residual models from the supplied labeled data."""
import numpy as np


class NativeLatentEnsemble:
    def __init__(self, ica_configs, latent_kwargs):
        self.ica_configs = ica_configs
        self.latent_kwargs = latent_kwargs

    def fit(self, x, y, prediction):
        import latent_models
        original = latent_models.FastICA
        self.models_ = []
        try:
            for config in self.ica_configs:
                def configured_ica(*args, **kwargs):
                    kwargs.update(config)
                    return original(*args, **kwargs)
                latent_models.FastICA = configured_ica
                self.models_.append(latent_models.LatentResidual(**self.latent_kwargs).fit(x, y, prediction))
        finally:
            latent_models.FastICA = original
        return self

    def predict(self, x):
        return np.mean([model.predict(x) for model in self.models_], axis=0)
