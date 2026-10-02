"""Continuous conditional response energy, trained by score derivatives.

Custom static scalar-Time model inspired by Hyvarinen (JMLR2005), not a
diffusion model or a reproduction of an entire predictive-coding paper.
Density integration returns a conditional median. Energy-descent response
modes are separate diagnostics and are never called medians or used to choose
outer steps. All features, target transforms and supervision are current-fit.
"""
import copy
import math
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from model_common import Preprocessor, threads

DEFAULTS=dict(backbone='attention',shape='fourier',origin='direct',n_bins=4,
    width=32,layers=2,heads=2,dropout=.05,lr=.001,weight_decay=.001,
    batch_size=128,max_epochs=180,patience=25)
FREQUENCIES=np.arange(1,9,dtype=float)*.5
POTENTIAL_AMPLITUDE=.5
QUADRATURE_LIMIT=10.
QUADRATURE_POINTS=401

def energy_terms(u,coefficients):
    """E, dE/du, d2E/du2 with bounded Fourier perturbations of Gaussian E.

    Coefficients [N,16], u[N]; first8 cosine, last8 sine. Tails remain
    Gaussian up to a bounded density ratio even when energy has many minima.
    """
    f=torch.as_tensor(FREQUENCIES,dtype=u.dtype,device=u.device)
    angle=u[:,None]*f;cs=angle.cos();sn=angle.sin()
    a,b=coefficients[:,:8],coefficients[:,8:]
    e=.5*u.square()+(a*cs+b*sn).sum(-1)
    g=u+(-a*f*sn+b*f*cs).sum(-1)
    h=1+(-a*f.square()*cs-b*f.square()*sn).sum(-1)
    return e,g,h

def score_objective(target,mean,scale,coefficients):
    # score=-dE/dt, div(score)=-d2E/dt2. The normalizing constant
    # depends on X/parameters but not t and cancels in these derivatives.
    _,g,h=energy_terms((target-mean)/scale,coefficients)
    return .5*(g/scale).square()-h/scale.square()

def density_grid(coefficients,points=QUADRATURE_POINTS):
    coefficients=np.asarray(coefficients,float)
    if coefficients.ndim!=2 or coefficients.shape[1]!=16 or not np.isfinite(coefficients).all():
        raise ValueError('Expected finite Nx16 response coefficients')
    u=np.linspace(-QUADRATURE_LIMIT,QUADRATURE_LIMIT,points)
    basis=np.r_[np.cos(FREQUENCIES[:,None]*u),np.sin(FREQUENCIES[:,None]*u)]
    e=.5*u[None,:]**2+coefficients@basis
    density=np.exp(-(e-e.min(1,keepdims=True)))
    areas=.5*(density[:,:-1]+density[:,1:])*np.diff(u)
    z=areas.sum(1,keepdims=True)
    if not np.isfinite(z).all() or (z<=0).any():raise FloatingPointError('Invalid normalization')
    return u,density/z,areas/z

def integrated_median(coefficients,points=QUADRATURE_POINTS):
    """Exact median of the finite-grid piecewise-linear density approximation.

    Integrate trapezoids, then solve area inside the crossing segment. This
    avoids nearest-grid/mixture-mean/mode substitution. It approximates the
    continuous unbounded density; the finite integration/discretization is
    explicit and is not a claim of exact posterior inference.
    """
    u,p,a=density_grid(coefficients,points)
    cumulative=np.cumsum(a,axis=1);idx=(cumulative<.5).sum(1).clip(0,len(u)-2)
    rows=np.arange(len(p));prefix=np.c_[np.zeros(len(p)),cumulative]
    remaining=(.5-prefix[rows,idx]).clip(0,a[rows,idx])
    p0=p[rows,idx];p1=p[rows,idx+1];width=u[idx+1]-u[idx]
    slope=(p1-p0)/width
    root=np.sqrt(np.maximum(p0*p0+2*slope*remaining,0.))
    distance=2*remaining/np.maximum(p0+root,np.finfo(float).tiny)
    return u[idx]+distance.clip(0,width)

def mode_trajectory(coefficients):
    """Separate label-free K0/K1/K3 response-mode diagnostic, never deployment."""
    coefficients=np.asarray(coefficients,float);u=np.zeros(len(coefficients));values=[]
    def terms(v):
        angle=v[:,None]*FREQUENCIES;a,b=coefficients[:,:8],coefficients[:,8:]
        e=.5*v*v+(a*np.cos(angle)+b*np.sin(angle)).sum(1)
        g=v+(-a*FREQUENCIES*np.sin(angle)+b*FREQUENCIES*np.cos(angle)).sum(1)
        return e,g
    e,g=terms(u);values.append(e.copy())
    for _ in range(3):
        rate=np.full(len(u),.2);accepted=np.zeros(len(u),bool);next_u=u.copy()
        for _ in range(20):
            candidate=u-rate*g;ce,_=terms(candidate)
            ok=(ce<=e+1e-12)&~accepted;next_u[ok]=candidate[ok];accepted|=ok
            rate[~accepted]*=.5
        u=next_u;e,g=terms(u);values.append(e.copy())
    return u,dict(normalized_response_energy=[float(v.mean()) for v in values],
        absolute_mode_movement=float(np.abs(u).mean()),diagnostic_only_not_median_or_step_selection=True)

class Block(nn.Module):
    def __init__(self,c):
        super().__init__();w=c['width'];self.n1=nn.LayerNorm(w);self.n2=nn.LayerNorm(w)
        self.att=nn.MultiheadAttention(w,c['heads'],dropout=c['dropout'],batch_first=True)
        self.ff=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Dropout(c['dropout']),nn.Linear(2*w,w))
    def forward(self,t):
        q=self.n1(t);t=t+self.att(q,q,q,need_weights=False)[0];return t+self.ff(self.n2(t))

class EnergyNet(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.c=c;g=c['n_bins']+1;w=c['width'];self.g=g
        if c['backbone']=='attention':
            self.maps=nn.ModuleList([nn.Linear(g,w) for _ in range(21)])
            self.cat=nn.Linear(d-21*g,w);self.field_id=nn.Parameter(torch.randn(1,22,w)*.02)
            self.cls=nn.Parameter(torch.randn(1,1,w)*.02)
            self.blocks=nn.ModuleList([Block(c) for _ in range(c['layers'])]);self.norm=nn.LayerNorm(w)
        else:self.body=nn.Sequential(nn.Linear(d,w),nn.GELU(),nn.Linear(w,w),nn.GELU())
        # Same head dimensions and random stream for Fourier/quadratic control.
        self.head=nn.Linear(w,18);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        with torch.no_grad():self.head.bias[1]=math.log(.8/2.) # .2+2.8*sigmoid=1
    def representation(self,x):
        if self.c['backbone']=='mlp':return self.body(x)
        tokens=torch.stack([m(x[:,i*self.g:(i+1)*self.g]) for i,m in enumerate(self.maps)]+[self.cat(x[:,21*self.g:])],1)
        tokens=tokens+self.field_id;t=torch.cat([self.cls.expand(len(x),-1,-1),tokens],1)
        for block in self.blocks:t=block(t)
        return self.norm(t[:,0])
    def forward(self,x):
        h=self.head(self.representation(x));mean=h[:,0];scale=.2+2.8*h[:,1].sigmoid()
        co=POTENTIAL_AMPLITUDE*h[:,2:].tanh()
        if self.c['shape']=='quadratic':co=co*0.
        return mean,scale,co

class ResponseEnergyModel:
    def __init__(self,config,prep,center,scale,net):
        self.config=config;self.prep=prep;self.center=center;self.scale=scale;self.net=net
    def parameters_for(self,x):
        self.net.eval();tx=torch.from_numpy(self.prep.transform(x));result=[]
        with torch.no_grad():
            for start in range(0,len(tx),128):
                result.append([v.numpy().astype(float) for v in self.net(tx[start:start+128])])
        if not result:return np.empty(0),np.empty(0),np.empty((0,16))
        return tuple(np.concatenate([v[k] for v in result]) for k in range(3))
    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():
            raise ValueError('Matching finite Nx2 parent required')
        threads()
        with threadpool_limits(limits=1):
            m,s,c=self.parameters_for(x);t=self.center+self.scale*(m+s*integrated_median(c))
        out=np.asarray(parent,float).copy()
        out[:,1]=t+parent[:,1] if self.config['origin']=='residual' else t
        return out
    def diagnostics(self,x):
        with threadpool_limits(limits=1):
            m,s,c=self.parameters_for(x);_,mode=mode_trajectory(c);u=integrated_median(c)
        # Conservative tail bound: e^(2*sum|coeff|) times normal tail.
        tail=np.exp(2*np.abs(c).sum(1))*math.erfc(QUADRATURE_LIMIT/math.sqrt(2))
        return dict(response_scale_range=[float(s.min()),float(s.max())],
            mean_abs_response_coefficients=float(np.abs(c).mean()),
            mean_abs_normalized_median_minus_location=float(np.abs(s*u).mean()),
            conservative_tail_mass_bound=float(tail.max()),mode_inference=mode)
    def save(self,path):
        torch.save(dict(config=self.config,prep=self.prep.__dict__,center=self.center,scale=self.scale,
            state=self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v.pop('prep'))
        net=EnergyNet(prep.output_dim,v['config']);net.load_state_dict(v.pop('state'))
        return cls(prep=prep,net=net,**v)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection OR frozen refit')
    c={**DEFAULTS,**config}
    if c['backbone'] not in ('attention','mlp') or c['shape'] not in ('fourier','quadratic') or c['origin'] not in ('direct','residual'):
        raise ValueError('Unknown energy mechanism')
    if not 1<=int(c['max_epochs'])<=180 or not 1<=int(c['patience'])<=25 or c['n_bins']!=4:
        raise ValueError('Undeclared budget or representation')
    if c['width']!=32 or c['layers']!=2 or c['heads']!=2:raise ValueError('No depth/width sweep')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not all(np.isfinite(v).all() for v in (y,parent,query_parent)):
        raise ValueError('Invalid fit/parent domain')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
        epochs=int(c['max_epochs'])
    else:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Refit recipe changed')
        epochs=int(selected_settings['epochs'])
        if not 0<=epochs<=int(c['max_epochs']):raise ValueError('Invalid frozen epoch')
    torch.manual_seed(int(seed));rng=np.random.default_rng(seed);prep=Preprocessor(x,names,c['n_bins'])
    target=y[:,1]-parent[:,1] if c['origin']=='residual' else y[:,1]
    center=float(np.median(target));scale=max(float(target.std()),1e-4)
    tx=torch.from_numpy(prep.transform(x));ty=torch.from_numpy(((target-center)/scale).astype('float32'))
    net=EnergyNet(prep.output_dim,c);model=ResponseEnergyModel(c,prep,center,scale,net)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    curves=[];best=float('inf');state=None;chosen=0;stale=0
    for epoch in range(epochs+1):
        if callback:callback()
        if epoch:
            net.train();order=rng.permutation(len(tx));losses=[]
            for start in range(0,len(tx),c['batch_size']):
                ix=order[start:start+c['batch_size']];opt.zero_grad();m,s,co=net(tx[ix])
                loss=score_objective(ty[ix],m,s,co).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite score objective')
                loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                opt.step();losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            m,s,co=net(tx);objective=float(score_objective(ty,m,s,co).mean())
        row=dict(epoch=epoch,fit_score_derivative_objective=objective,
            fit_time_mae=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),
            fit_density=model.diagnostics(x),fit_rows=len(x),
            query_labels_used_for_energy_fit=False,energy_descent_mode_not_deployment_median=True)
        if epoch:row['training_dropout_score_objective']=float(np.mean(losses))
        if selection_y is not None:
            mae=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean())
            row['selection_time_mae']=mae
            if mae<best-1e-7:best=mae;chosen=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    settings={**c,'epochs':chosen if selection_y is not None else epochs,'target_order':['Iron','Time'],
        'Iron_unchanged':True,'current_fit_response_transform':True,
        'objective':'conditional Hyvarinen score matching, no query labels/no noise targets',
        'output_statistic':'continuous conditional density median via finite piecewise-linear quadrature',
        'mode_steps_diagnostic_only':True,'full_joint_predictive_coding':False}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings=settings,curves=curves)
