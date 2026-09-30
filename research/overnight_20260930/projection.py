"""Fit-only low-dimensional coordinates learned from honest training residuals."""
import numpy as np
from sklearn.preprocessing import StandardScaler


class ResidualProjectionView:
    def __init__(self,config):self.config=dict(config)

    def fit(self,x,target):
        x=np.asarray(x,float);target=np.asarray(target,float).reshape(-1)
        if x.ndim!=2 or len(x)!=len(target) or len(x)<24 or not np.isfinite(x).all() or not np.isfinite(target).all():
            raise ValueError('Finite fit rows and training residuals required')
        self.scaler=StandardScaler().fit(x);z=self.scaler.transform(x)
        covariance=z.T@z/len(z)
        eig,vec=np.linalg.eigh(covariance+.05*np.eye(z.shape[1]))
        self.whitener=(vec/np.sqrt(eig))@vec.T
        w=z@self.whitener
        kind=self.config.get('projection_kind','sliced_moments')
        if kind=='pca':
            operator=covariance
            _,v=np.linalg.eigh(operator);self.directions=v[:,::-1][:,:min(4,z.shape[1])]
            projected=z@self.directions
        elif kind=='sliced_moments':
            operator=np.zeros_like(covariance);overall=w.T@w/len(w)
            self.slices=[]
            for ids in np.array_split(np.argsort(target,kind='stable'),8):
                a=w[ids];mean=a.mean(0);centered=a-mean;cov=centered.T@centered/len(a)
                deviation=overall-cov
                operator+=len(a)/len(w)*(np.outer(mean,mean)+deviation@deviation)
                self.slices.append({'count':len(ids),'training_residual_min':float(target[ids].min()),'training_residual_max':float(target[ids].max())})
            _,v=np.linalg.eigh(operator);self.directions=v[:,::-1][:,:min(4,z.shape[1])]
            projected=w@self.directions
        else:raise ValueError('Unknown projection kind')
        self.eigenvalues=np.linalg.eigvalsh(operator)[::-1]
        self.output_scaler=StandardScaler().fit(projected)
        self.mean_=self.output_scaler.mean_;self.scale_=self.output_scaler.scale_
        self.groups={f'learned_direction_{i}':[i] for i in range(projected.shape[1])}
        return self

    def transform(self,x):
        z=self.scaler.transform(np.asarray(x,float))
        if self.config.get('projection_kind','sliced_moments')=='sliced_moments':z=z@self.whitener
        return self.output_scaler.transform(z@self.directions)

    def manifest(self):
        return {'kind':'residual_projection','projection_kind':self.config.get('projection_kind','sliced_moments'),
                'fit_scope':'Current fit rows and their independently OOF parent residuals only; no query labels',
                'output_dimensions':len(self.mean_),'feature_groups':self.groups,
                'whitening_shrinkage':.05,'slices':8,'eigenvalues':self.eigenvalues.tolist(),
                'directions':self.directions.tolist(),'query_boundary':'Frozen feature transform, no inference-time fitting'}
