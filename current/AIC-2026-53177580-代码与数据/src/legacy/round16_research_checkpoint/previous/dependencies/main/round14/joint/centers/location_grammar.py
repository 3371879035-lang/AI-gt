"""Alternative center estimators within the frozen R13 finite grammar.

Only the unlabeled context center is changed. The context standard deviation,
candidate width grid, response transformations and amplitude rules are retained.
No identifier or target enters a location estimator.
"""
import numpy as np
from posterior_grammar import PosteriorGrammar
from compressed_grammar import CompressedGrammar


def location(a,kind):
    median=np.median(a,axis=0)
    if kind=='median':return median
    lo,hi=np.quantile(a,[.35,.65],axis=0)
    middle=np.array([a[(a[:,j]>=lo[j])&(a[:,j]<=hi[j]),j].mean() for j in range(a.shape[1])])
    if kind=='middle30':return middle
    if kind=='half_middle30':return .5*(median+middle)
    if kind=='huber05':
        scale=1.4826*np.median(np.abs(a-median),axis=0)
        scale=np.maximum(scale,1e-12)
        center=median.copy()
        for _ in range(100):
            residual=(a-center)/scale
            weights=np.minimum(1.,.5/np.maximum(np.abs(residual),1e-12))
            updated=(weights*a).sum(0)/weights.sum(0)
            if np.max(np.abs((updated-center)/scale))<1e-10:
                center=updated;break
            center=updated
        return center
    raise ValueError(kind)


class _LocationMixin:
    def set_location(self,kind):
        self.location_kind=kind
        return self

    def fit(self,X,y,reference,context,training_offset=None):
        # Translation leaves every feature's standard deviation unchanged.
        # The inherited grammar uses context solely for center and scale, so
        # this adapter changes the requested location without modifying any
        # training/validation inputs or any historical source implementation.
        columns=list(reference.features)+(['coal_rate','all_quality'] if reference.target=='time' else [])
        arr=context[columns].to_numpy()
        selected=location(arr,self.location_kind)
        if self.location_kind=='median':proxy=context
        else:
            proxy=context.copy()
            proxy[columns]=arr+selected-np.median(arr,axis=0)
        super().fit(X,y,reference,proxy,training_offset)
        self.diagnostics['location_kind']=self.location_kind
        self.diagnostics['location_shift_standardized']=((selected-np.median(arr,axis=0))/arr.std(0)).tolist()
        self.diagnostics['scale_translation_difference']=float(np.max(np.abs(proxy[columns].std(ddof=0).to_numpy()-arr.std(0))/arr.std(0)))
        return self


class LocationPosteriorGrammar(_LocationMixin,PosteriorGrammar):
    pass


class LocationCompressedGrammar(_LocationMixin,CompressedGrammar):
    pass
