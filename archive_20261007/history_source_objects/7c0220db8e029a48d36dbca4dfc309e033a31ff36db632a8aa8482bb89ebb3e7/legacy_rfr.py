"""From-scratch representation boosting, independent of all teacher outputs.

Inspired by RFRBoost (ICML 2025), Algorithm 2. This is a declared adaptation:
i.i.d. tanh features, FIT-only affine statistics, smooth absolute or squared
head risk, no query-dependent batch norm, no author's weights or datasets.
Each learned residual block updates hidden coordinates, then the complete
linear head is re-estimated. No output scaling or per-query corrections.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import copy
import numpy as np
from scipy.optimize import brentq


def metric(y,p):
    w=np.abs(np.asarray(y)-np.asarray(p)).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))


def loss_derivatives(residual,kind,delta):
    if kind=='mse':
        return .5*residual**2,residual,np.ones_like(residual)
    if kind!='smooth_absolute': raise ValueError(kind)
    h=np.hypot(residual,delta)
    return h-delta,residual/h,(delta/h)**2/h


def head_solve(phi,target,kind='smooth_absolute',delta=.01,ridge=.0001,initial=None):
    """Converged damped Newton solve for each convex target head.

    Objective sum over targets of mean per-row loss + ridge/2 ||w||^2.
    Intercept is unpenalized. Fail closed on nonstationary solutions.
    """
    d=np.column_stack((np.ones(len(phi)),phi));n=len(d)
    penalty=np.ones(d.shape[1])*ridge;penalty[0]=0
    if initial is None:
        w=np.linalg.solve(d.T@d/n+np.diag(penalty),d.T@target/n)
    else:w=np.array(initial,dtype=np.float64,copy=True)
    iterations=[];stats=[];fallbacks=[]
    for k in range(target.shape[1]):
        wk=w[:,k].copy()
        def objective(v):
            l,_,_=loss_derivatives(d@v-target[:,k],kind,delta)
            return float(l.mean()+.5*np.dot(penalty*v,v))
        for iteration in range(150):
            r=d@wk-target[:,k];_,g,h=loss_derivatives(r,kind,delta)
            grad=d.T@g/n+penalty*wk
            if np.max(np.abs(grad))<=1e-8:break
            H=d.T@(h[:,None]*d)/n+np.diag(penalty)
            direction=np.linalg.solve(H,grad)
            decrease=float(grad@direction)
            if decrease<0 or not np.isfinite(decrease):raise FloatingPointError('Invalid head Newton direction')
            old=objective(wk);step=1.
            for _ in range(45):
                candidate=wk-step*direction
                if objective(candidate)<=old-1e-4*step*decrease:
                    wk=candidate;break
                step*=.5
            else:
                from high_precision import refine
                wk,record=refine(d,target[:,k],wk,penalty,kind,delta);record.update(target=k,reason='original_Armijo_failed');fallbacks.append(record);break
        r=d@wk-target[:,k];_,g,_=loss_derivatives(r,kind,delta)
        stationarity=float(np.max(np.abs(d.T@g/n+penalty*wk)))
        if stationarity>1e-8:
            from high_precision import refine
            original_stationarity=stationarity
            wk,record=refine(d,target[:,k],wk,penalty,kind,delta);record.update(target=k,reason='original_stationarity_failed',original_stationarity=original_stationarity);fallbacks.append(record)
            r=d@wk-target[:,k];_,g,_=loss_derivatives(r,kind,delta)
            stationarity=float(np.max(np.abs(d.T@g/n+penalty*wk)))
            if stationarity>1e-8:raise FloatingPointError('Original threshold still failed')
        w[:,k]=wk;iterations.append(iteration+1);stats.append(stationarity)
    info=dict(newton_iterations=iterations,head_stationarity=stats,
                  head_objective=float(sum(loss_derivatives(d@w-target,kind,delta)[0].mean(0))+.5*np.sum(penalty[:,None]*w*w)))
    if fallbacks:info['high_precision_fallbacks']=fallbacks
    return w,info


def functional_block(features,phi,head,target,kind,delta,ridge):
    """Normalized negative functional gradient mapped by ridge least squares."""
    pred=np.column_stack((np.ones(len(phi)),phi))@head
    _,g,_=loss_derivatives(pred-target,kind,delta)
    gradient=g@head[1:].T
    norm=float(np.linalg.norm(gradient))
    if norm<=1e-14:return np.zeros((features.shape[1],phi.shape[1])),dict(gradient_norm=norm,direction_rms=0.,direction_alignment=0.)
    negative=-np.sqrt(len(phi))*gradient/norm
    A=np.linalg.solve(features.T@features/len(phi)+ridge*np.eye(features.shape[1]),features.T@negative/len(phi))
    direction=features@A
    return A,dict(gradient_norm=norm,direction_rms=float(np.sqrt(np.mean(np.sum(direction**2,axis=1)))),
                  direction_alignment=float(-np.sum(direction*gradient)/len(phi)))


def line_search(pred,direction,target,kind,delta):
    """FIT convex line search; nonnegative alpha, no validation observations."""
    if not np.any(direction):return 0.
    def derivative(a):
        _,g,_=loss_derivatives(pred+a*direction-target,kind,delta)
        return float(np.mean(np.sum(g*direction,axis=1)))
    d0=derivative(0.)
    if d0>=0:return 0.
    upper=1.
    for _ in range(30):
        if derivative(upper)>=0:break
        upper*=2.
    else:raise FloatingPointError('Unbracketed convex line search')
    return float(brentq(derivative,0.,upper,xtol=1e-12,rtol=1e-12))


class RFRModel:
    def __init__(self,cfg):self.cfg=dict(cfg)
    def _raw(self,x):
        # Physically ignore all lawful or NaN teacher slots at 22 and beyond.
        raw=np.asarray(x,dtype=np.float64)[:,:22]
        if raw.ndim!=2 or raw.shape[1]!=22 or not np.isfinite(raw).all():raise ValueError('Finite raw22 required')
        return raw
    def _z(self,x):return (self._raw(x)-self.center)/self.scale
    def _phi0(self,z):return np.column_stack((z,np.tanh(z@self.initial_matrix+self.initial_bias)))
    def _features(self,z,phi,layer):
        return np.tanh(np.column_stack((phi,z))@layer['random_matrix']+layer['random_bias'])
    def _prediction(self,phi,head):
        pred=np.column_stack((np.ones(len(phi)),phi))@head
        return np.maximum(pred,.001)*self.units
    def fit(self,x,y,selection=None,fixed=None,seed=0):
        raw=self._raw(x);y=np.asarray(y,dtype=np.float64)
        if y.shape!=(len(raw),2) or not np.isfinite(y).all() or np.any(y<=0):raise ValueError('Positive FIT dual targets required')
        self.center=raw.mean(0);self.scale=np.maximum(raw.std(0),1e-8);self.units=y.mean(0)
        z=self._z(x);target=y/self.units;rng=np.random.default_rng(seed)
        width=int(self.cfg.get('width',64));random_features=int(self.cfg.get('random_features',128))
        if width<=22:raise ValueError('Representation width must exceed raw22')
        self.initial_matrix=rng.normal(size=(22,width-22))/np.sqrt(22)
        self.initial_bias=rng.uniform(-1,1,size=width-22)
        self.layers=[];phi=self._phi0(z)
        kind=self.cfg.get('risk','smooth_absolute');delta=.01;ridge=.0001;eta=.5
        self.head,hstat=head_solve(phi,target,kind,delta,ridge)
        chosen=0;bestscore=-float('inf');best=None;curves=[]
        maxlayers=int(fixed if fixed is not None else self.cfg.get('max_layers',32))
        if self.cfg.get('mechanism','representation')=='fixed':maxlayers=0
        check_every=int(self.cfg.get('check_every',1))
        def record(step,event):
            nonlocal chosen,bestscore,best
            p=self._prediction(phi,self.head)
            row=dict(step=step,training=metric(y,p),floor_fraction=float(np.mean(np.column_stack((np.ones(len(phi)),phi))@self.head<.001)),
                     representation_rms=float(np.sqrt(np.mean(phi**2))),**hstat,**event)
            if selection is not None and fixed is None:
                row['selection']=metric(selection[1],self.predict(selection[0]))
                if row['selection']['score']>bestscore:
                    bestscore=row['selection']['score'];chosen=step
                    best=copy.deepcopy((self.layers,self.head))
            curves.append(row)
        record(0,{})
        for step in range(1,maxlayers+1):
            layer=dict(random_matrix=rng.normal(size=(width+22,random_features))/np.sqrt(width+22),random_bias=rng.uniform(-1,1,size=random_features))
            features=self._features(z,phi,layer)
            A,event=functional_block(features,phi,self.head,target,kind,delta,ridge)
            d=features@A;pred=np.column_stack((np.ones(len(phi)),phi))@self.head
            alpha=line_search(pred,d@self.head[1:],target,kind,delta)
            layer.update(A=A,alpha=eta*alpha)
            updated=phi+layer['alpha']*d
            event.update(alpha=float(alpha),representation_change_rms=float(np.sqrt(np.mean((updated-phi)**2))),
                         fit_fixed_head_loss_before=float(np.mean(loss_derivatives(pred-target,kind,delta)[0])),
                         fit_fixed_head_loss_after=float(np.mean(loss_derivatives(np.column_stack((np.ones(len(updated)),updated))@self.head-target,kind,delta)[0])))
            if event['fit_fixed_head_loss_after']>event['fit_fixed_head_loss_before']+1e-10:raise FloatingPointError('Representation line search increased FIT loss')
            self.layers.append(layer);phi=updated;self.head,hstat=head_solve(phi,target,kind,delta,ridge,self.head)
            if step%check_every==0 or step==maxlayers:record(step,event)
        if best is not None:self.layers,self.head=best
        return dict(steps=chosen if best is not None else maxlayers,curves=curves,
                    parameters=int(self.initial_matrix.size+self.initial_bias.size+self.head.size+sum(l['A'].size+l['random_matrix'].size+l['random_bias'].size+1 for l in self.layers)),
                    independent_raw22=True,teacher_slots_read=False,external_weights_used=False,
                    selection_used_only_for_completed_checkpoint=selection is not None and fixed is None,
                    fixed_ignores_selection=fixed is not None)
    def predict(self,x):
        z=self._z(x);phi=self._phi0(z)
        for layer in self.layers:phi=phi+layer['alpha']*(self._features(z,phi,layer)@layer['A'])
        return self._prediction(phi,self.head)


def create(cfg):return RFRModel(cfg)
