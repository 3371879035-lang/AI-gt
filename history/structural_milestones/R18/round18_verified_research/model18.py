"""R18 reconstruction candidate: verified R16 plus explicitly identified modules.
This does not claim to recover or reproduce the incumbent strong-sharing R17.
All module coefficients are fitted using training labels only. The frozen global
steps were selected on the repeatedly reused development partitions.
"""
from env18 import *
from compact18 import CompactCurve18
from anova17 import AnovaKernel17
from additive17 import AdditiveCorrection17
from curvature18 import CurvatureCorrection18

class Round18Regressor:
    def fit(self, X, y, context, inner=None, base=None):
        self.base = base if base is not None else Round16Regressor().fit(X,y,context,inner if inner is not None else inner_oof(X,y))
        if inner is None:
            inner=inner_oof(X,y)
        time_ref,iron_ref=self.base.base.time,self.base.base.iron
        p=self.base.predict(X)
        r8=self.base.base.base.r12.base.base
        p8=r8.predict(X)
        self.curve=CompactCurve18(target='time',center_mix=.5,group='both',grid=.005,temperature=2.,offset=0.,width='local').fit(X,y,p,time_ref,context)
        self.anova=AnovaKernel17(coordinate='response',bandwidth=1.5,order=1,alpha=100,signal='sign').fit(X,y,p,time_ref,iron_ref)
        self.additive=AdditiveCorrection17(columns='all',basis='rank',alpha=10000,signal='sign',source='proxy',orthogonal=True).fit(X,y,p,time_ref,iron_ref,inner=inner,ptr8=p8)
        self.curvature_iron=CurvatureCorrection18(target='iron',alpha=100000,signal='sign').fit(X,y,iron_ref,p8)
        self.curvature_time=CurvatureCorrection18(target='time',alpha=100000,signal='mean').fit(X,y,time_ref,p8)
        return self
    def components(self,X):
        p=self.base.predict(X)
        r8=self.base.base.base.r12.base.base
        pair=self.base.base.base.r12.pair.predict(X)
        out=dict(curve=1.5*self.curve.predict(X),anova=self.anova.predict(X)*np.array([.25,.5]),additive=self.additive.predict(X)*np.array([0.,-1.]),pair=pair*np.array([.25,0.]),r8=np.log(r8.predict(X)/p)*np.array([0.,-.25]),curvature_iron=-self.curvature_iron.predict(X),curvature_time=-self.curvature_time.predict(X))
        return p,out
    def predict(self,X):
        p,d=self.components(X)
        return p*np.exp(sum(d.values()))
