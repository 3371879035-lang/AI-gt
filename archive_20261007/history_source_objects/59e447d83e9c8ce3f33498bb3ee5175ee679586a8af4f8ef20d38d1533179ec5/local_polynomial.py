"""DNNR-inspired local Taylor readout with robust absolute-error fitting.

This is NOT the paper implementation: it fits a polynomial at each query,
using a supervised fit-only global sensitivity metric and local IRLS. Query
labels are never accessible. An identical-neighborhood mean is the control.
"""
import numpy as np
import torch
from threadpoolctl import threadpool_limits


class LocalPolynomial:
    def __init__(self,config,names,center,scale,levels,z,y,yc,ys,metric):
        self.config=config;self.names=list(names);self.center=center;self.scale=scale
        self.levels=levels;self.z=z;self.y=y;self.yc=yc;self.ys=ys;self.metric=metric
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22:raise ValueError('Expected official fields')
        ci=self.names.index('spout_no'); ni=[i for i in range(22) if i!=ci]
        filled=np.where(np.isfinite(x),x,self.center)
        numeric=np.clip((filled[:,ni]-self.center[ni])/self.scale[ni],-8,8)
        cat=np.column_stack([filled[:,ci]==v for v in self.levels]).astype(float)
        return np.column_stack((numeric,cat))
    def predict(self,x,parent=None,exclude=None):
        with threadpool_limits(limits=1):return self._predict(x,exclude)
    def _predict(self,x,exclude=None):
        q=self.transform(x);answers=[];k=min(int(self.config['neighbors']),len(self.z)-(exclude is not None))
        for start in range(0,len(q),32):
            qq=q[start:start+32];diff=self.z[None,:,:]-qq[:,None,:]
            distance=np.square(diff*self.metric[None,None,:]).sum(2)
            if exclude is not None:distance[np.arange(len(qq)),exclude[start:start+32]]=np.inf
            idx=np.argpartition(distance,k-1,axis=1)[:,:k]
            dd=np.take_along_axis(diff,idx[:,:,None],axis=1)
            dist=np.take_along_axis(distance,idx,axis=1)
            yy=self.y[idx]
            weights=np.exp(-dist/np.maximum(dist.max(1,keepdims=True),1e-8))
            if self.config['readout']=='mean':
                ans=(weights[:,:,None]*yy).sum(1)/weights.sum(1)[:,None]
            else:
                components=[np.ones((len(qq),k,1)),dd]
                if self.config['order']==2:components.append(np.square(dd[:,:,:21]))
                design=np.concatenate(components,axis=2)
                n=design.shape[2];ridge=np.eye(n)*float(self.config['ridge']);ridge[0,0]=1e-8
                values=[]
                for target in range(2):
                    ww=weights.copy();beta=None
                    for iteration in range(int(self.config['irls_steps'])):
                        gram=np.einsum('bni,bn,bnj->bij',design,ww,design,optimize=True)+ridge[None]
                        rhs=np.einsum('bni,bn,bn->bi',design,ww,yy[:,:,target],optimize=True)
                        beta=np.linalg.solve(gram,rhs[:,:,None])[:,:,0]
                        residual=yy[:,:,target]-np.einsum('bni,bi->bn',design,beta,optimize=True)
                        ww=weights/np.maximum(np.abs(residual),float(self.config['smooth_absolute']))
                    values.append(beta[:,0])
                ans=np.column_stack(values)
            answers.append(ans)
        return np.concatenate(answers)*self.ys+self.yc if answers else np.empty((0,2))
    def save(self,path):torch.save(self.__dict__,path)
    @classmethod
    def load(cls,path):return cls(**torch.load(path,map_location='cpu',weights_only=False))


DEFAULTS=dict(neighbors=192,order=1,readout='local_taylor',ridge=.05,irls_steps=5,smooth_absolute=.06)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection or frozen refit, never both')
    c={**DEFAULTS,**config}
    if selected_settings is not None:
        for key in DEFAULTS:
            if key in selected_settings:c[key]=selected_settings[key]
    if callback:callback()
    x=np.asarray(x,float);y=np.asarray(y,float)
    if y.shape!=(len(x),2) or not np.isfinite(y).all():raise ValueError('Bad fit labels')
    center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0);center=np.where(np.isfinite(center),center,0)
    filled=np.where(np.isfinite(x),x,center);scale=np.maximum(filled.std(0),1e-6)
    ci=list(names).index('spout_no');levels=np.unique(filled[:,ci]).tolist()
    yc=np.median(y,axis=0);ys=np.maximum(y.std(0),1e-3)
    model=LocalPolynomial(c,names,center,scale,levels,None,None,yc,ys,None)
    z=model.transform(x);ny=(y-yc)/ys
    with threadpool_limits(limits=1):
        aug=np.column_stack((np.ones(len(z)),z));r=np.eye(aug.shape[1])*.1;r[0,0]=1e-8
        coef=np.linalg.solve(aug.T@aug+r,aug.T@ny)[1:]
    sensitivity=np.sqrt(np.square(coef).sum(1))
    metric=np.clip(sensitivity/np.maximum(np.median(sensitivity),1e-5),.25,4.)
    model.z=z;model.y=ny;model.metric=metric
    prediction=model.predict(query_x);train=model.predict(x,exclude=np.arange(len(x)))
    settings={**c,'epochs':1,'parent_used':False,'fit_only_memory':True,
              'architecture_inspired_not_exact_paper_reproduction':True,'target_order':['Iron','Time']}
    return dict(model=model,prediction=prediction,train_prediction=train,selected_settings=settings,
                curves=[dict(epoch=1,solver='local IRLS/Taylor' if c['readout']!='mean' else 'identical local weighted mean',
                             fit_rows=len(x),query_labels_not_used_by_solver=True)])
