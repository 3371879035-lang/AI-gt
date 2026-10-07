"""Fit-only spline lifting of the historical Time coordinates and interactions."""
import numpy as np
from sklearn.preprocessing import StandardScaler,SplineTransformer


class TaskSplineView:
    def __init__(self,config):
        self.config=dict(config)
        self.indices=list(config['signal_indices']);self.pairs=[tuple(p) for p in config['signal_pairs']]

    def _blocks(self,x):
        z=self.raw_scaler.transform(np.asarray(x,float)[:,self.indices])
        blocks=[z[:,j:j+1] if t is None else t.transform(z[:,j:j+1]) for j,t in enumerate(self.transforms)]
        for a,b in self.pairs:
            aa,bb=blocks[self.indices.index(a)],blocks[self.indices.index(b)]
            blocks.append((aa[:,:,None]*bb[:,None,:]).reshape(len(z),-1))
        return blocks

    def fit(self,x):
        self.raw_scaler=StandardScaler().fit(np.asarray(x,float)[:,self.indices])
        z=self.raw_scaler.transform(np.asarray(x,float)[:,self.indices])
        self.transforms=[None if len(np.unique(z[:,j]))<=2 else SplineTransformer(n_knots=17,degree=3,include_bias=True,knots='quantile').fit(z[:,j:j+1]) for j in range(z.shape[1])]
        blocks=self._blocks(x);self.means=[b.mean(0) for b in blocks]
        self.block_scales=[max(float(np.sqrt(np.mean((b-m)**2))),1e-6) for b,m in zip(blocks,self.means)]
        start=0;self.groups={}
        for j,b in enumerate(blocks):
            self.groups[f'main_{j}' if j<len(self.indices) else f'pair_{j-len(self.indices)}']=list(range(start,start+b.shape[1]));start+=b.shape[1]
        self.mean_=np.concatenate(self.means)
        self.scale_=np.concatenate([np.full(b.shape[1],s) for b,s in zip(blocks,self.block_scales)])
        return self

    def transform(self,x):
        return np.column_stack([(b-m)/s for b,m,s in zip(self._blocks(x),self.means,self.block_scales)])

    def manifest(self):
        return {'kind':'task_spline_blocks','signal_indices':self.indices,'signal_pairs':self.pairs,'n_knots':17,
                'output_dimensions':len(self.mean_),'feature_groups':self.groups,'fit_scope':'current fit rows only',
                'normalization':'one RMS scale per block, not rare-column variance amplification',
                'raw_feature_mean':self.raw_scaler.mean_.tolist(),'raw_feature_scale':self.raw_scaler.scale_.tolist()}
