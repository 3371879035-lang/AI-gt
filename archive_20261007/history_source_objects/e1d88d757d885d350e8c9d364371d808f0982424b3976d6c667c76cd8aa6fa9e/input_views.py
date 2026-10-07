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


class TaskSpectralView(TaskSplineView):
    """Keep main spline blocks; restrict pair tensors to smooth eigenmodes.

    The projection uses the analytic coefficient roughness operator, not labels
    or query data. Six modes per margin bound each pair to 36 coordinates.
    """
    def _blocks(self,x):
        blocks=super()._blocks(x)
        for k,(qa,qb) in enumerate(self.pair_maps):
            a,b=self.pairs[k]
            aa,bb=blocks[self.indices.index(a)]@qa,blocks[self.indices.index(b)]@qb
            blocks[len(self.indices)+k]=(aa[:,:,None]*bb[:,None,:]).reshape(len(x),-1)
        return blocks

    def fit(self,x):
        self.pair_maps=[]
        super().fit(x)
        raw=super()._blocks(x)
        for a,b in self.pairs:
            maps=[]
            for block in (raw[self.indices.index(a)],raw[self.indices.index(b)]):
                n=block.shape[1];d=np.diff(np.eye(n),n=2,axis=0)
                maps.append(np.linalg.eigh(d.T@d)[1][:,:min(6,n)])
            self.pair_maps.append(maps)
        blocks=self._blocks(x);self.means=[b.mean(0) for b in blocks]
        self.block_scales=[max(float(np.sqrt(np.mean((b-m)**2))),1e-6) for b,m in zip(blocks,self.means)]
        start=0;self.groups={}
        for j,b in enumerate(blocks):
            self.groups[f'main_{j}' if j<len(self.indices) else f'pair_{j-len(self.indices)}']=list(range(start,start+b.shape[1]));start+=b.shape[1]
        self.mean_=np.concatenate(self.means)
        self.scale_=np.concatenate([np.full(b.shape[1],s) for b,s in zip(blocks,self.block_scales)])
        return self

    def manifest(self):
        result=super().manifest();result.update(kind='task_spectral_blocks',pair_basis='six smallest roughness eigenmodes per margin',pair_dimensions=[int(a.shape[1]*b.shape[1]) for a,b in self.pair_maps])
        return result


class ParentContextView:
    """OOF parent predictions at fit, predicted parent context at query."""
    def __init__(self,config):self.config=dict(config)

    def _values(self,x,parent):
        p=np.asarray(parent,float)
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():
            raise ValueError('Finite positive paired parent predictions required')
        context=np.column_stack([np.log(p[:,0]),np.log(p[:,1]),np.log(p[:,0]/p[:,1])])
        return context if self.config.get('context_only',False) else np.column_stack([x,context])

    def fit(self,x,parent):
        values=self._values(x,parent);self.scaler=StandardScaler().fit(values)
        self.mean_=self.scaler.mean_;self.scale_=self.scaler.scale_
        if self.config.get('context_only',False):self.groups={'predicted_parent':[0,1,2]}
        else:
            self.groups={k:list(v) for k,v in self.config['feature_groups'].items()}
            self.groups['predicted_parent']=list(range(x.shape[1],values.shape[1]))
        return self

    def transform(self,x,parent):return self.scaler.transform(self._values(x,parent))

    def manifest(self):
        return {'kind':'parent_context','context':['log predicted Iron','log predicted Time','log predicted rate'],
                'fit_scope':'fit rows plus independently cross-fitted parent predictions only',
                'context_only':self.config.get('context_only',False),'output_dimensions':len(self.mean_),
                'feature_groups':self.groups,'query_boundary':'Predictions only, no true labels; query never refits scaler.'}
