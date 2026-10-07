"""Three explicit mechanisms; candidate training never receives evaluation labels."""
import importlib.util
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent;WORK=HERE.parent
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
product=load('_r20_product',WORK/'structural_dream_20260927_r03_confirm/distribution.py')
roots=load('_r20_roots',WORK/'structural_dream_20260927_r17_roots/neural.py')
oof=load('_r20_oof5',HERE/'oof5.py')
TRIPLE=['upper_press_diff','lower_press_diff','coke_rate']

def validate_recipe(recipe):
    if not isinstance(recipe,dict):raise ValueError('Expected recipe')
    family=recipe.get('family','triad_product')
    if family=='triad_product':
        if set(recipe)-{'family','enabled','base_recipe','target_scope'}:raise ValueError('Unknown field')
        p=dict(family=family,enabled=True,target_scope='time',base_recipe={});p.update(recipe)
        if type(p['enabled']) is not bool or p['target_scope']!='time':raise ValueError('Triad is Time only')
        p['base_recipe']=product.validate_recipe(p['base_recipe'])
        b=p['base_recipe']
        if b['mode']!='median_mae' or b['target_scope']!='time' or b['backbone']!='additive' or not all(n in (b['input_features'] or []) for n in TRIPLE):
            raise ValueError('Expected explicit additive Time baseline and pressure/coke inputs')
        return p
    if family in ('inverse_median','oof5_iron'):
        if set(recipe)-{'family','target_scope'}:raise ValueError('Unknown field')
        scope='both' if family=='inverse_median' else 'iron'
        if recipe.get('target_scope',scope)!=scope:raise ValueError('Invalid scope')
        return dict(family=family,target_scope=scope)
    raise ValueError('Unknown family')

def make_triad(indices,rank,seed):
    import torch
    from torch import nn
    class Triad(nn.Module):
        def __init__(self):
            super().__init__();self.indices=indices
            g=torch.Generator().manual_seed(seed+107)
            self.weight=nn.Parameter(torch.randn(3,rank,generator=g)*.5)
            self.bias=nn.Parameter(torch.zeros(3,rank))
            self.readout=nn.Parameter(torch.zeros(rank,1))
        def forward(self,x):
            a=x[:,self.indices,None]*self.weight+self.bias
            factors=torch.tanh(a)-torch.tanh(self.bias)
            return factors.prod(1)@self.readout/np.sqrt(rank)
    return Triad()

def posterior_median(model,x,grid_size=161):
    """Fixed bounded quadrature; posterior median of each positive target.

    [-6,6] matches the parent's inference range. Boundary mass is reported,
    never silently described as an unbounded exact posterior.
    """
    grid=np.linspace(-6.,6.,grid_size);step=grid[1]-grid[0]
    u,v=np.meshgrid(grid,grid,indexing='ij');z=np.column_stack([u.ravel(),v.ravel()])
    decoded=roots.basis(z,model.degree)[0]@model.coef
    constant=-.5*(np.einsum('bi,ij,bj->b',decoded,model.precision,decoded)+np.einsum('bi,ij,bj->b',z,model.prior_precision,z))
    # Trapezoid endpoint weights for numerical integration.
    quadrature=np.ones((grid_size,grid_size));quadrature[[0,-1],:]*=.5;quadrature[:,[0,-1]]*=.5
    constant+=np.log(quadrature.ravel())
    a=(np.asarray(x,float)-model.xcenter)/model.xscale
    med=[];edge=[];err=[]
    for start in range(0,len(a),32):
        logw=(a[start:start+32]@model.precision@decoded.T)+constant
        w=np.exp(logw-logw.max(1)[:,None]);w/=w.sum(1)[:,None]
        err.extend(np.abs(w.sum(1)-1));w=w.reshape(-1,grid_size,grid_size)
        edge.extend(w[:,[0,-1],:].sum((1,2))+w[:,1:-1,[0,-1]].sum((1,2)))
        cols=[]
        for marginal in (w.sum(2),w.sum(1)):
            # Interpolate between probability-mass cell centers, avoiding half-bin bias.
            cdf=np.cumsum(marginal,axis=1)-.5*marginal
            cols.append([np.interp(.5,c,grid) for c in cdf])
        med.append(np.column_stack(cols))
    pred=np.exp(np.clip(model.ycenter+np.concatenate(med)*model.yscale,-20,20))
    return pred,dict(grid_size=grid_size,grid_step=float(step),range=[-6,6],
        max_boundary_mass=float(max(edge)),normalization_error=float(max(err)),
        decision='coordinatewise posterior median under fixed training-fitted Gaussian decoder')

def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    p=validate_recipe(recipe)
    if p['family']=='oof5_iron':
        pred,meta=oof.fit_predict({},X_train,y_train,X_eval,seed,feature_names)
        meta['recipe']=p;return pred,meta
    if p['family']=='inverse_median':
        x,y,xe=[np.asarray(a,float) for a in (X_train,y_train,X_eval)]
        if x.ndim!=2 or xe.ndim!=2 or xe.shape[1]!=x.shape[1] or y.shape!=(len(x),2) or len(x)<30 or len(xe)<1 or not all(np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any():raise ValueError('Invalid data')
        with threadpool_limits(limits=1):
            model=roots.Inverse(2).fit(x,y);pred,diagnostic=posterior_median(model,xe)
            train,training_diagnostic=posterior_median(model,x)
        return pred,dict(recipe=p,seed=seed,target_scope='both',fitted_state_sha256=model.state_hash(),
            train_predictions=train,posterior=diagnostic,training_posterior=training_diagnostic,
            evaluation_labels_used=False,evaluation_features_used_for_fitting=False)
    original=product._model
    def build(x_width,y,cols,b,local_seed):
        base=original(x_width,y,cols,b,local_seed)
        if not p['enabled']:return base
        import torch
        from torch import nn
        class Extended(nn.Module):
            def __init__(self):
                super().__init__();self.base=base
                self.triad=make_triad([b['input_features'].index(n) for n in TRIPLE],8,local_seed)
            @property
            def backbone(self):return self.base.backbone
            @property
            def median_head(self):return self.base.median_head
            def forward(self,x):
                return self.base(x)*torch.exp(torch.clamp(self.triad(x),-10.,10.))
        return Extended()
    product._model=build
    try:pred,meta=product.fit_predict(p['base_recipe'],X_train,y_train,X_eval,seed,feature_names)
    finally:product._model=original
    meta.update(recipe=p,structural_change='Rank-8 pressure/pressure/coke third-order term, jointly fitted with original Product; centered-axis anchoring is not statistical orthogonality',
        triad_enabled=p['enabled'],triad_features=TRIPLE,additional_parameters=56 if p['enabled'] else 0)
    return pred,meta
