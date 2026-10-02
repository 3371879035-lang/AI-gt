"""Sum versus agreement-product geometry across fit-bound neural experts."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.gaussian_process.kernels import Kernel, Hyperparameter


class ExpertGeometryKernel(Kernel):
    def __init__(self, group_sizes, mode='additive', length_scale=1., variance=.1):
        self.group_sizes=group_sizes; self.mode=mode
        self.length_scale=length_scale; self.variance=variance

    @property
    def hyperparameter_length_scale(self):
        return Hyperparameter('length_scale', 'numeric', (.1, 40.))

    @property
    def hyperparameter_variance(self):
        return Hyperparameter('variance', 'numeric', (.001, 3.))

    def __call__(self, X, Y=None, eval_gradient=False):
        X=np.asarray(X,float)
        if not self.group_sizes or any(int(n)<1 for n in self.group_sizes) or sum(self.group_sizes)!=X.shape[1]:
            raise ValueError('Invalid expert feature groups')
        if self.mode not in ('additive','pooled'): raise ValueError('Unknown expert geometry')
        if eval_gradient and Y is not None: raise ValueError('Fit gradients require Y=None')
        same=Y is None;Y=X if same else np.asarray(Y,float)
        if Y.ndim!=2 or Y.shape[1]!=X.shape[1] or not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError('Invalid expert coordinates')
        matrices=[];distances=[];start=0
        for size in self.group_sizes:
            d=cdist(X[:,start:start+size],Y[:,start:start+size],metric='sqeuclidean')/size
            d/=float(self.length_scale)**2;start+=size;distances.append(d)
            if self.mode=='additive':matrices.append(np.exp(-.5*d))
        if self.mode=='additive':
            base=np.mean(matrices,axis=0)
            derivative=np.mean([k*d for k,d in zip(matrices,distances)],axis=0)
        else:
            d=np.mean(distances,axis=0);base=np.exp(-.5*d);derivative=base*d
        K=float(self.variance)*base
        if not eval_gradient:return K
        # sklearn orders these log hyperparameters alphabetically.
        return K,np.stack([float(self.variance)*derivative,K],axis=-1)

    def diag(self,X):return np.full(len(X),float(self.variance))
    def is_stationary(self):return True
