"""Frozen small center-estimation correction on the original R13 predictor."""
import numpy as np
from compressed_grammar import CompressedGrammar
from location_grammar import LocationCompressedGrammar


class TimeCenterCorrection:
    def fit(self,X,y,baseline_r8,context,original_time=None):
        reference=baseline_r8.base.base.time_scale
        target=np.log(np.asarray(y)[:,1])
        offset=np.log(baseline_r8.predict(X)[:,1])
        self.original=(CompressedGrammar(amplitude_grid=.005,offset=True)
                       .fit(X,target,reference,context,offset)
                       if original_time is None else original_time)
        self.alternative=(LocationCompressedGrammar(amplitude_grid=.005,offset=True)
                          .set_location('huber05')
                          .fit(X,target,reference,context,offset))
        self.diagnostics=self.alternative.diagnostics
        return self

    def log_delta(self,X):
        # R13's time generator is already applied at0.5. The frozen new
        # estimator replaces half of that generator contribution:0.5*0.5.
        dt=.25*(self.alternative.predict(X)-self.original.predict(X))
        return np.column_stack([.38*dt,dt])

    def predict(self,X,prior,original_r13):
        base=prior.base.predict(X)
        latent=prior.predict(X)-base
        core=base*np.exp(original_r13.log_delta(X))
        return core*np.exp(self.log_delta(X))+latent
