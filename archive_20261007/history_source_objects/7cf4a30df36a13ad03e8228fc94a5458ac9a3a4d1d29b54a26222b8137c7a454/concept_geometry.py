"""FIT-only supervised geometry: 14 latent-Iron + 13 Time block concepts.

This is the two standalone components, NOT the complete V16/C063 ancestry.
It is fitted on all authorized FIT labels and is NOT a row-excluded teacher.
Query inference accepts only x; no query targets or refitting API is available.
"""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
from source_geometry import IMQJointBasis, PSplineTime, UC, V16_TIME_COLS

FEATURES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp',
 'coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff',
 'lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg',
 'air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate',
 'coke_rate','spout_no']

def require(v,m):
    if not v: raise ValueError(m)

def feature_frame(x):
    x=np.asarray(x,dtype=np.float64)
    require(x.ndim==2 and x.shape[1]==22 and np.isfinite(x).all(),'22 finite ordered fields')
    require(np.isin(x[:,21],[0.,1.]).all(),'Canonical category0/1')
    return pd.DataFrame(x,columns=FEATURES)

class GeometryConcepts:
    def fit(self,fit_x,fit_y,fit_ids):
        require(not hasattr(self,'imq'),'No in-place refitting of saved geometry')
        d=feature_frame(fit_x); y=np.asarray(fit_y,dtype=np.float64)
        ids=np.asarray(fit_ids)
        require(y.shape==(len(d),2) and np.isfinite(y).all() and (y>0).all(),'FIT targets')
        require(ids.ndim==1 and len(ids)==len(d) and len(np.unique(ids))==len(ids),'Unique FIT IDs')
        require(len(d)>=20,'At least20 FIT rows for engineering geometry')
        self.fit_ids=ids.astype(str).copy()
        self.imq=IMQJointBasis().fit(d,np.log(y))
        self.time=PSplineTime().fit(d,np.log(y[:,1]))
        self.imq_widths=[13]*len(UC)+[13*13]
        self.time_widths=[]
        for j,tr in enumerate(self.time.transforms):
            self.time_widths.append(1 if tr is None else int(tr.n_features_out_))
        from source_geometry import V16_TIME_PAIRS
        self.time_widths += [self.time_widths[V16_TIME_COLS.index(a)]*
                             self.time_widths[V16_TIME_COLS.index(b)] for a,b in V16_TIME_PAIRS]
        self.latent_coef=self.imq.model.coef_[0]-.35*self.imq.model.coef_[1]
        self.intercepts=np.array([self.imq.model.intercept_[0]-.35*self.imq.model.intercept_[1],self.time.ymean])
        self.units=y.mean(0)
        c=self.transform(fit_x)
        self.concept_mean=c.mean(0); self.concept_scale=c.std(0)
        self.constant=self.concept_scale==0
        self.concept_scale=np.where(self.constant,1.,self.concept_scale)
        self.initial_theta=np.zeros((2,27))
        self.initial_theta[0,:14]=self.concept_scale[:14]
        self.initial_theta[1,14:]=self.concept_scale[14:]
        # Keep analytic coefficients even on FIT-constant concepts: their query
        # values may move. Only the learnable residual is masked in ConceptModel.
        self.initial_intercepts=self.intercepts+np.array([self.concept_mean[:14].sum(),self.concept_mean[14:].sum()])
        require(np.isfinite(c).all() and c.shape==(len(d),27),'27 finite concepts')
        return self

    @staticmethod
    def block_contributions(design,coef,widths):
        require(sum(widths)==design.shape[1]==len(coef),'Declared block width equals native design')
        ends=np.cumsum([0]+list(widths))
        return np.column_stack([design[:,a:b]@coef[a:b] for a,b in zip(ends[:-1],ends[1:])])

    def transform(self,query_features):
        d=feature_frame(query_features)
        a=self.block_contributions(self.imq._design(d,False),self.latent_coef,self.imq_widths)
        b=self.block_contributions(self.time._design(d,False),self.time.coef,self.time_widths)
        return np.column_stack([a,b])

    def native_predict(self,query_features):
        d=feature_frame(query_features)
        j=self.imq.predict(d); t=self.time.predict_log(d)
        return np.exp(np.column_stack([j[:,0]-.35*j[:,1]+.35*t,t]))

    def concept_predict(self,query_features):
        c=self.transform(query_features)
        latent=self.intercepts[0]+c[:,:14].sum(1)
        time=self.intercepts[1]+c[:,14:].sum(1)
        return np.exp(np.column_stack([latent+.35*time,time]))

    def statistics(self):
        return {k:copy.deepcopy(getattr(self,k)) for k in
                ('concept_mean','concept_scale','constant','units','initial_theta','initial_intercepts')}

