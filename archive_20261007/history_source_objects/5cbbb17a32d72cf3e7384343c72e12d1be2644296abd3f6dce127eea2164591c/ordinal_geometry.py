import numpy as np

class Prep:
    def __init__(self,x,names):
        self.names=list(names)
        if len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:raise ValueError('Official schema required')
        self.cat=names.index('spout_no');self.num=[i for i in range(22) if i!=self.cat]
        z=np.asarray(x,float)[:,self.num];z=np.where(np.isfinite(z),z,np.nan)
        self.center=np.nanmedian(z,axis=0);self.center=np.where(np.isfinite(self.center),self.center,0.)
        z=np.where(np.isfinite(z),z,self.center);self.scale=np.maximum(np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0),1e-4)
        cat=np.asarray(x)[:,self.cat];self.levels=np.unique(cat[np.isfinite(cat)])
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22:raise ValueError('Expected Nx22')
        z=x[:,self.num];z=np.where(np.isfinite(z),z,self.center);z=np.clip((z-self.center)/self.scale,-8,8)
        return np.column_stack([z]+[x[:,self.cat]==v for v in self.levels]+[~np.isin(x[:,self.cat],self.levels)]).astype('float32')
