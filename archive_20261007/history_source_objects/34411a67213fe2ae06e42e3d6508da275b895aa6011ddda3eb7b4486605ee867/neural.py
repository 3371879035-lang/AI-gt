"""Independent dual-target partition and inverse roots, with training-only state."""
from __future__ import annotations
import hashlib
import time
import numpy as np
from threadpoolctl import threadpool_limits

DEFAULTS = dict(family='soft_tree', target_scope='both', shared=True, degree=2, leaf_affine=False,
    trees=16, depth=3, epochs=240, min_epochs=30, patience=35, eval_every=5,
    batch_size=256, learning_rate=.003, weight_decay=.003)


def validate_recipe(recipe):
    if not isinstance(recipe, dict) or set(recipe)-set(DEFAULTS):
        raise ValueError('Unknown recipe field')
    p={**DEFAULTS, **recipe}
    if p['family'] not in ('soft_tree', 'inverse') or p['target_scope']!='both':
        raise ValueError('Independent dual-target roots only')
    if type(p['shared']) is not bool or type(p['leaf_affine']) is not bool or p['degree'] not in (1,2):
        raise ValueError('Invalid mechanism')
    for key in ('trees','depth','epochs','min_epochs','patience','eval_every','batch_size'):
        if type(p[key]) is not int or p[key]<1: raise ValueError(key)
    if p['depth']>5 or p['trees']>64 or p['epochs']>600 or p['min_epochs']>p['epochs']:
        raise ValueError('Invalid training budget')
    for key in ('learning_rate','weight_decay'):
        if not np.isfinite(p[key]) or p[key]<0: raise ValueError(key)
    if not 0<p['learning_rate']<=.03: raise ValueError('learning_rate')
    return p


def digest(*arrays):
    h=hashlib.sha256()
    for value in arrays:
        a=np.ascontiguousarray(value)
        h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
    return h.hexdigest()


def state_hash(model):
    return digest(*[v.detach().cpu().numpy() for v in model.state_dict().values()])


def basis(z,degree):
    """Decoder basis and exact derivative with respect to the two unknown targets."""
    u,v=z[:,0],z[:,1];one=np.ones(len(z));zero=np.zeros(len(z))
    b=[one,u,v];du=[zero,one,zero];dv=[zero,zero,one]
    if degree==2:
        b += [u*u,u*v,v*v];du += [2*u,v,zero];dv += [zero,u,2*v]
    return np.column_stack(b),np.stack([np.column_stack(du),np.column_stack(dv)],axis=-1)


class Inverse:
    """MAP-style inverse regression; a statistical decoder, not a causal law."""
    def __init__(self,degree):self.degree=degree

    def fit(self,x,y):
        self.xcenter=x.mean(0);self.xscale=np.maximum(x.std(0),1e-6)
        ly=np.log(y);self.ycenter=ly.mean(0);self.yscale=np.maximum(ly.std(0),1e-6)
        a=(x-self.xcenter)/self.xscale;z=(ly-self.ycenter)/self.yscale
        b,_=basis(z,self.degree)
        penalty=np.eye(b.shape[1])*.001;penalty[0,0]=0
        self.coef=np.linalg.solve(b.T@b/len(x)+penalty,b.T@a/len(x))
        residual=a-b@self.coef;cov=residual.T@residual/len(x)
        # Fixed shrinkage, identical for linear/quadratic models; no eval selection.
        self.precision=np.linalg.inv(.5*cov+.5*np.diag(np.diag(cov))+.001*np.eye(x.shape[1]))
        self.prior_precision=np.linalg.inv(z.T@z/len(z)+.01*np.eye(2))
        ax=np.column_stack([np.ones(len(a)),a]);ridge=np.eye(ax.shape[1])*.01;ridge[0,0]=0
        self.start_coef=np.linalg.solve(ax.T@ax/len(x)+ridge,ax.T@z/len(x))
        self.fit_diagnostics=dict(decoder_reconstruction_mse=float(np.mean(residual**2)),
            decoder_parameters=int(self.coef.size),inverse_covariance_condition=float(np.linalg.cond(self.precision)),
            covariance_shrinkage=.5,prior_weight=1.,decoder_ridge=.001,
            scope='Training-label decoder and training-only prior; inference receives features only')
        return self

    def state_hash(self):
        return digest(self.xcenter,self.xscale,self.ycenter,self.yscale,self.coef,
                      self.precision,self.prior_precision,self.start_coef)

    def objective(self,z,a):
        residual=basis(z,self.degree)[0]@self.coef-a
        return .5*(np.einsum('bi,ij,bj->b',residual,self.precision,residual)+
                   np.einsum('bi,ij,bj->b',z,self.prior_precision,z))

    def solve(self,x):
        a=(x-self.xcenter)/self.xscale
        if self.degree==1:
            coef=self.coef[1:]
            z=np.linalg.solve(coef@self.precision@coef.T+self.prior_precision,
                ((a-self.coef[0])@self.precision@coef.T).T).T
            return z,dict(iterations=0,max_objective_increase=0.,method='exact_linear_posterior_mode')
        initial=np.column_stack([np.ones(len(a)),a])@self.start_coef
        # Two fixed starts, per-sample selection by decoder objective only.
        starts=[np.clip(initial,-6.,6.),np.zeros_like(initial)]
        finished=[];max_increase=0.;traces=[];convergence=[]
        for z in starts:
            trace=[]
            for step in range(40):
                b,j=basis(z,2);res=b@self.coef-a
                derivative=np.einsum('bki,kf->bfi',j,self.coef)
                grad=np.einsum('bfi,fg,bg->bi',derivative,self.precision,res)+z@self.prior_precision
                hessian=np.einsum('bfi,fg,bgj->bij',derivative,self.precision,derivative)
                hessian+=self.prior_precision[None]+.01*np.eye(2)[None]
                direction=np.linalg.solve(hessian,grad[...,None])[...,0]
                direction=np.clip(direction,-2.,2.)
                before=self.objective(z,a);updated=z.copy();best=before.copy()
                # Each query makes its own acceptance decision, independent of batch/order.
                for power in range(9):
                    candidate=np.clip(z-direction*(.5**power),-6.,6.)
                    loss=self.objective(candidate,a);take=loss<best
                    updated[take]=candidate[take];best[take]=loss[take]
                max_increase=max(max_increase,float(np.max(best-before)))
                trace.append(dict(step=step+1,mean_objective=float(best.mean()),
                    improved_rows=int(np.sum(best<before-1e-10))))
                change=np.max(np.abs(updated-z));z=updated
                if change<1e-7:break
            finished.append(z);traces.append(trace)
            convergence.append(float(np.max(np.abs(grad))))
        losses=np.stack([self.objective(z,a) for z in finished],axis=1)
        choice=np.argmin(losses,axis=1);z=np.stack(finished,axis=1)[np.arange(len(x)),choice]
        return z,dict(iterations=max(map(len,traces)),max_objective_increase=max_increase,
            method='damped_Gauss_Newton_two_fixed_starts',traces=traces,
            selected_second_start=int(np.sum(choice)),last_max_gradient_by_start=convergence,
            warning='Local posterior modes; no guarantee of global optimum or conditional median')

    def predict(self,x):
        z,meta=self.solve(np.asarray(x,float))
        return np.exp(np.clip(self.ycenter+z*self.yscale,-20,20)),meta


def tree_model(features,p,seed,linear):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    groups=1 if p['shared'] else 2;outputs=2 if p['shared'] else 1
    class SoftTrees(nn.Module):
        def __init__(self):
            super().__init__()
            self.skip=nn.Linear(features,2)
            with torch.no_grad():
                self.skip.weight.copy_(torch.tensor(linear[1:].T,dtype=torch.float32))
                self.skip.bias.copy_(torch.tensor(linear[0],dtype=torch.float32))
            directions=torch.randn(groups,p['trees'],p['depth'],features)*.02
            for g in range(groups):
                for t in range(p['trees']):
                    for d in range(p['depth']): directions[g,t,d,(t*p['depth']+d)%features]+=1
            self.directions=nn.Parameter(directions)
            self.thresholds=nn.Parameter(torch.randn(groups,p['trees'],p['depth'])*.4)
            self.leaves=nn.Parameter(torch.zeros(groups,p['trees'],2**p['depth'],outputs))
            if p['leaf_affine']:
                self.slopes=nn.Parameter(torch.zeros(groups,p['trees'],2**p['depth'],p['depth'],outputs))
            bits=((torch.arange(2**p['depth'])[:,None]>>torch.arange(p['depth']))&1).float()
            self.register_buffer('bits',bits)
        def routes(self,x):
            direction=self.directions/self.directions.norm(dim=-1,keepdim=True).clamp_min(1e-6)
            gates=torch.sigmoid(torch.einsum('bf,gtdf->bgtd',x,direction)-self.thresholds)
            b=self.bits[None,None,None,:,:]
            return (gates[:,:,:,None,:]*b+(1-gates[:,:,:,None,:])*(1-b)).prod(-1)
        def forward(self,x):
            raw=torch.einsum('bgtn,gtno->bgo',self.routes(x),self.leaves)/(p['trees']**.5)
            if p['leaf_affine']:
                direction=self.directions/self.directions.norm(dim=-1,keepdim=True).clamp_min(1e-6)
                coords=torch.einsum('bf,gtdf->bgtd',x,direction)
                local=torch.einsum('bgtd,gtndo->bgtno',coords,self.slopes)
                raw=raw+(self.routes(x)[...,None]*local).sum((2,3))/(p['trees']**.5)
            correction=raw[:,0,:] if p['shared'] else raw[:,:,0]
            return self.skip(x)+correction
    return SoftTrees()


def tree_stage(x,y,p,seed,stop=None,fixed_epochs=None):
    import torch
    c=x.mean(0);s=np.maximum(x.std(0),1e-6)
    yc=np.log(y).mean(0);ys=np.maximum(np.log(y).std(0),1e-6);denom=y.mean(0)
    a=np.clip((x-c)/s,-12,12);z=(np.log(y)-yc)/ys
    aug=np.column_stack([np.ones(len(a)),a]);penalty=np.eye(aug.shape[1])*.01;penalty[0,0]=0
    linear=np.linalg.solve(aug.T@aug/len(x)+penalty,aug.T@z/len(x))
    model=tree_model(x.shape[1],p,seed,linear)
    tx=torch.tensor(a,dtype=torch.float32);ty=torch.tensor(y,dtype=torch.float32)
    tc,ts,td=[torch.tensor(v,dtype=torch.float32) for v in (yc,ys,denom)]
    def decode(v):return torch.exp((tc+ts*v).clamp(-20,20))
    def infer(values):
        model.eval()
        with torch.no_grad():
            t=torch.tensor(np.clip((values-c)/s,-12,12),dtype=torch.float32)
            return decode(model(t)).numpy().astype(float)
    def metric(values,labels):return float(np.mean(np.abs(infer(values)-labels)/denom))
    curve=[dict(epoch=0,training_normalized_mae=metric(x,y),
                inner_stop_normalized_mae=None if stop is None else metric(*stop))]
    best=float('inf') if stop is None else curve[0]['inner_stop_normalized_mae']
    selected=0;last_improvement=0
    opt=torch.optim.AdamW(model.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
    rng=np.random.default_rng(seed+117)
    epochs=p['epochs'] if fixed_epochs is None else fixed_epochs
    for epoch in range(1,epochs+1):
        model.train()
        for ix in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/p['batch_size']))):
            loss=torch.mean(torch.abs(decode(model(tx[ix]))-ty[ix])/td)
            if not torch.isfinite(loss):raise FloatingPointError('Invalid loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if epoch%p['eval_every']==0 or epoch==epochs:
            score=None if stop is None else metric(*stop)
            curve.append(dict(epoch=epoch,training_normalized_mae=metric(x,y),inner_stop_normalized_mae=score))
            if score is not None and score<best-1e-7:
                best=score;selected=epoch;last_improvement=epoch
            if stop is not None and epoch>=p['min_epochs'] and epoch-last_improvement>=p['patience']:break
    meta=dict(selected_epochs=selected if stop is not None else fixed_epochs,executed_epochs=curve[-1]['epoch'],
        curve=curve,trainable_parameters=sum(v.numel() for v in model.parameters()),
        fitted_state_sha256=digest(c,s,yc,ys,*[v.detach().numpy() for v in model.state_dict().values()]),
        linear_initialization='Training-only ridge log-target predictor, not a champion/teacher',
        preprocessing_mean=c.tolist(),preprocessing_scale=s.tolist(),
        loss='Mean of raw target MAE divided by training target mean',
        partition_groups=1 if p['shared'] else 2)
    return infer,meta


def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    start=time.perf_counter();p=validate_recipe(recipe)
    x,y,xe=[np.asarray(v,float) for v in (X_train,y_train,X_eval)]
    if x.ndim!=2 or xe.ndim!=2 or x.shape[1]!=xe.shape[1] or y.shape!=(len(x),2) or len(x)<30 or not len(xe):
        raise ValueError('Matching arrays and Nx2 targets required')
    if not all(np.isfinite(v).all() for v in (x,y,xe)) or (y<=0).any():raise ValueError('Nonfinite features or nonpositive targets')
    if feature_names is not None and (len(feature_names)!=x.shape[1] or len(set(feature_names))!=len(feature_names)):
        raise ValueError('Feature identity mismatch')
    with threadpool_limits(limits=1):
        if p['family']=='inverse':
            model=Inverse(p['degree']).fit(x,y)
            pred,inversion=model.predict(xe);train,training_inversion=model.predict(x)
            meta=dict(fitted_state_sha256=model.state_hash(),decoder=model.fit_diagnostics,
                inversion=inversion,training_inversion=training_inversion,
                trainable_parameters=int(model.coef.size),fit_count=1,seed_affects_fit=False,
                loss='Training feature decoder squared loss; inference MAP, not MAE aligned')
        else:
            import torch
            from sklearn.model_selection import train_test_split
            torch.set_num_threads(1)
            tr,va=train_test_split(np.arange(len(x)),test_size=.2,random_state=seed)
            _,inner=tree_stage(x[tr],y[tr],p,seed,stop=(x[va],y[va]))
            infer,meta=tree_stage(x,y,p,seed,fixed_epochs=inner['selected_epochs'])
            pred=infer(xe);train=infer(x)
            meta.update(inner=inner,inner_train_indices=tr.tolist(),inner_stop_indices=va.tolist(),fit_count=2)
    if not np.isfinite(pred).all() or (pred<=0).any():raise FloatingPointError('Invalid predictions')
    meta.update(recipe=p,seed=seed,feature_names=feature_names,train_predictions=train,
        training_data_sha256=digest(x,y),train_rows=len(x),evaluation_rows=len(xe),
        target_scope='both',evaluation_labels_used=False,uses_champion_or_teacher=False,
        fitted_training_predictions_not_oof=True,runtime_seconds=time.perf_counter()-start)
    return pred,meta
