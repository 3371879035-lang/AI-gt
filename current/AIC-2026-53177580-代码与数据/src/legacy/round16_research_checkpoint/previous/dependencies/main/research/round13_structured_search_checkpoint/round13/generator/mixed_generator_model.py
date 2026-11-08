"""Fixed mixed generator correction, selected on the first development split.

Compose with the retained R10 latent-only predictor, replacing R12's scale
correction. Context contains released input features only. This class does
not load datasets or use sample IDs, validation labels, or test labels.
"""
from copy import deepcopy
from pathlib import Path
import sys,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'round10'))
from env10 import FEATURES
from posterior_grammar import PosteriorGrammar
from compressed_grammar import CompressedGrammar

class MixedGeneratorCorrection:
    def fit(self,X,y,baseline,context):
        X=X[FEATURES];context=context[FEATURES];y=np.asarray(y)
        self.iron_reference=deepcopy(baseline.base.base.iron_center)
        self.time_reference=deepcopy(baseline.base.base.time_scale)
        ptr=baseline.predict(X)
        self.iron=PosteriorGrammar(grid=.1,offset=False).fit(X,np.log(y[:,0])-.38*np.log(y[:,1]),self.iron_reference,context)
        self.time=CompressedGrammar(amplitude_grid=.005,offset=True).fit(X,np.log(y[:,1]),self.time_reference,context,np.log(ptr[:,1]))
        self.iron.collapse(4.)
        self.context_rows=len(context)
        return self

    def log_delta(self,X):
        X=X[FEATURES]
        di=self.iron.predict(X,4.)-self.iron_reference.predict(X)
        dt=.5*(self.time.predict(X)-self.time_reference.predict(X))
        return np.column_stack([di+.38*dt,dt])

    def predict(self,X,prior):
        """prior must be R10 LatentOnlyRegressor, not the R12 correction."""
        X=X[FEATURES];base=prior.base.predict(X)
        return prior.predict(X)+base*np.expm1(self.log_delta(X))
