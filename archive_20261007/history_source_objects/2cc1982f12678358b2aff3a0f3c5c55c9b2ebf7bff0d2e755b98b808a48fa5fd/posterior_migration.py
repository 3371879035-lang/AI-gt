"""Restricted Bayesian additive trees for physical Iron, parent Time unchanged.

Original implementation inspired by author's grow/prune BART implementation,
https://github.com/balajiln/pgbart . This is NOT Particle Gibbs. Finite sampled
Gaussian-mixture predictive median, not convergence-certified exact posterior.
Cherry migration treatment versus evaluate-and-veto control after identical40 sweeps.
Both retain original grow/prune moves; leaf/noise
inference and mixture-median readout remain active in both arms. No targets
other than current fit Iron enter the posterior. Inner labels select clock.
"""
import os,ctypes
def available_gib():
    if os.name!='nt':
        with open('/proc/meminfo') as f:return next(float(s.split()[1])/1048576 for s in f if s.startswith('MemAvailable:'))
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.avail/2**30
if available_gib()<5.9:raise MemoryError('Preimport5.9GiB admission')
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import math,json,copy,hashlib
import numpy as np
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
NATIVE_LIMIT=threadpool_limits(limits=1)
DEFAULTS=dict(arm='migrate_cherry',trees=32,max_epochs=160,burn_in=40,thin=5,max_depth=4,min_leaf=8,cutpoints=15)
SEED=2026100301

def guard(callback=None):
    if available_gib()<5:raise MemoryError('Runtime5GiB reserve')
    if callback:callback()

class Prep:
    def __init__(self,x,names):
        x=np.asarray(x,float);self.names=list(names)
        if x.ndim!=2 or x.shape[1]!=22 or len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:raise ValueError('Official22 schema')
        self.cat=names.index('spout_no');self.num=[i for i in range(22) if i!=self.cat]
        z=x[:,self.num];self.center=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in z.T])
        z=np.where(np.isfinite(z),z,self.center);self.scale=np.maximum(z.std(0),1e-6)
        self.levels=np.unique(x[np.isfinite(x[:,self.cat]),self.cat])
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22:raise ValueError('Prediction22 schema')
        z=x[:,self.num];z=np.clip((np.where(np.isfinite(z),z,self.center)-self.center)/self.scale,-8,8)
        cat=np.column_stack([x[:,self.cat]==v for v in self.levels]+[~np.isin(x[:,self.cat],self.levels)])
        return np.c_[z,cat.astype(float)]

def make_grid(z,c):
    # Midpoints between adjacent DISTINCT own-fit values, selected by a fixed
    # evenly spaced index grid. No query X, target or query label in this grid.
    grid=[]
    for j in range(z.shape[1]):
        u=np.unique(z[:,j]);mid=(u[:-1]+u[1:])/2
        if len(mid)>c['cutpoints']:mid=mid[np.unique(np.linspace(0,len(mid)-1,c['cutpoints']).astype(int))]
        grid.extend((j,float(t)) for t in mid)
    return grid

def node(rows,depth,z,grid,c):
    rules=[]
    if depth<c['max_depth'] and len(rows)>=2*c['min_leaf']:
        for j,t in grid:
            n=int(np.count_nonzero(z[rows,j]<=t))
            if c['min_leaf']<=n<=len(rows)-c['min_leaf']:rules.append((j,t))
    return dict(rows=rows,depth=depth,rules=rules,value=0.)

def leaves(tree):
    if 'rule' not in tree:return [tree]
    return leaves(tree['left'])+leaves(tree['right'])

def grow_nodes(tree):return [v for v in leaves(tree) if v['rules']]
def prune_nodes(tree):
    if 'rule' not in tree:return []
    here=[tree] if 'rule' not in tree['left'] and 'rule' not in tree['right'] else []
    return here+prune_nodes(tree['left'])+prune_nodes(tree['right'])

def clone(tree):
    out=tree.copy()
    if 'rule' in tree:out['left']=clone(tree['left']);out['right']=clone(tree['right'])
    return out

def pack(tree,topology=False):
    if 'rule' not in tree:return {} if topology else dict(value=float(tree['value']))
    return dict(rule=list(tree['rule']),left=pack(tree['left'],topology),right=pack(tree['right'],topology))

def topology_hash(trees):return hashlib.sha256(json.dumps([pack(t,True) for t in trees],sort_keys=True).encode()).hexdigest()

def tree_predict(tree,z):
    out=np.empty(len(z),float)
    def visit(t,idx):
        if 'rule' not in t:out[idx]=t['value'];return
        j,v=t['rule'];m=z[idx,j]<=v;visit(t['left'],idx[m]);visit(t['right'],idx[~m])
    visit(tree,np.arange(len(z)));return out

def split_prob(tree):return .95/(1+tree['depth'])**2 if tree['rules'] else 0.
def log_prior(tree):
    p=split_prob(tree)
    if 'rule' not in tree:return math.log1p(-p)
    return math.log(p)-math.log(len(tree['rules']))+log_prior(tree['left'])+log_prior(tree['right'])

def normal_stats(r,sigma2,tau2):
    v=1/(len(r)/sigma2+1/tau2);mu=v*float(r.sum())/sigma2
    logz=-.5*len(r)*math.log(2*math.pi*sigma2)-.5*float(r@r)/sigma2+.5*math.log(v/tau2)+.5*mu*mu/v
    return mu,v,logz
def log_marginal(tree,r,sigma2,tau2):return sum(normal_stats(r[t['rows']],sigma2,tau2)[2] for t in leaves(tree))
def move_probability(tree,kind):
    g=bool(grow_nodes(tree));p=bool(prune_nodes(tree))
    return (.5 if g and p else 1.) if (g if kind=='grow' else p) else 0.

def proposal(tree,kind,index,rule_index,z,grid,c):
    """Return reversible structural proposal and exact forward/reverse logs."""
    out=clone(tree)
    if kind=='grow':
        g=grow_nodes(out);v=g[index];rule=v['rules'][rule_index];j,t=rule
        qf=math.log(move_probability(tree,'grow'))-math.log(len(g))-math.log(len(v['rules']))
        rows=v['rows'];m=z[rows,j]<=t;v['rule']=rule
        v['left']=node(rows[m],v['depth']+1,z,grid,c);v['right']=node(rows[~m],v['depth']+1,z,grid,c)
        qr=math.log(move_probability(out,'prune'))-math.log(len(prune_nodes(out)))
    elif kind=='prune':
        p=prune_nodes(out);v=p[index]
        qf=math.log(move_probability(tree,'prune'))-math.log(len(p))
        del v['left'],v['right'],v['rule'];v['value']=0.
        qr=math.log(move_probability(out,'grow'))-math.log(len(grow_nodes(out)))-math.log(len(v['rules']))
    else:raise ValueError('Move')
    return out,qf,qr

def log_accept(tree,out,qf,qr,r,sigma2,tau2):
    return log_prior(out)-log_prior(tree)+log_marginal(out,r,sigma2,tau2)-log_marginal(tree,r,sigma2,tau2)+qr-qf

def structural_step(tree,r,sigma2,tau2,z,grid,c,rng,active):
    g=grow_nodes(tree);p=prune_nodes(tree)
    if not g and not p:return tree,dict(proposed=0,accepted=0,proposed_log_accept=None)
    kind='grow' if rng.random()<move_probability(tree,'grow') else 'prune'
    pool=g if kind=='grow' else p;idx=int(rng.integers(len(pool)))
    ri=int(rng.integers(len(pool[idx]['rules']))) if kind=='grow' else 0
    out,qf,qr=proposal(tree,kind,idx,ri,z,grid,c)
    a=log_accept(tree,out,qf,qr,r,sigma2,tau2);accepted=math.log(max(float(rng.random()),1e-300))<min(0.,a)
    # Frozen control evaluates the same algorithm, but vetoes structural changes
    # after burn-in; no claim of identical later gradients or random trajectories.
    return (out if accepted and active else tree),dict(proposed=1,accepted=int(accepted and active),proposed_log_accept=float(a))


def change_nodes(tree):
    # A cherry has two terminal children. Its own rows and rule domain do not
    # change when its rule changes, nor does the eligible-cherry set.
    return [v for v in prune_nodes(tree) if len(v['rules'])>1]

def change_proposal(tree,index,alternative_index,z,grid,c):
    out=clone(tree);eligible=change_nodes(out);v=eligible[index]
    alternatives=[r for r in v['rules'] if r!=v['rule']]
    rule=alternatives[alternative_index];j,t=rule;rows=v['rows'];mask=z[rows,j]<=t
    qf=-math.log(len(eligible))-math.log(len(alternatives))
    v['rule']=rule;v['left']=node(rows[mask],v['depth']+1,z,grid,c)
    v['right']=node(rows[~mask],v['depth']+1,z,grid,c)
    qr=-math.log(len(change_nodes(out)))-math.log(len(v['rules'])-1)
    return out,qf,qr

def change_step(tree,residual,sigma2,tau2,z,grid,c,rng,active):
    pool=change_nodes(tree)
    if not pool:return tree,dict(proposed=0,accepted=0,log_accept=None)
    index=int(rng.integers(len(pool)));ri=int(rng.integers(len(pool[index]['rules'])-1))
    out,qf,qr=change_proposal(tree,index,ri,z,grid,c)
    a=log_accept(tree,out,qf,qr,residual,sigma2,tau2)
    accepted=math.log(max(float(rng.random()),1e-300))<min(0.,a)
    return (out if accepted and active else tree),dict(proposed=1,accepted=int(accepted and active),log_accept=float(a))

def mixture_median(means,sigmas):
    means=np.asarray(means,float);sigmas=np.asarray(sigmas,float)
    if means.ndim!=2 or sigmas.shape!=(len(means),) or not np.isfinite(means).all() or not np.isfinite(sigmas).all() or (sigmas<=0).any():raise ValueError('Positive finite mixture')
    if means.shape[1]==0:return np.empty(0)
    # min/max component means bracket the median of a mixture of symmetric
    # positive-scale Gaussians. Equal means return that mean exactly.
    low=means.min(0);high=means.max(0)
    for _ in range(60):
        middle=(low+high)/2;cdf=np.zeros(means.shape[1])
        # Explicit sample-order additions give the same arithmetic per query
        # regardless of batch width; numpy axis-reduction selects other paths
        # for one-column versus many-column arrays.
        for mu,sigma in zip(means,sigmas):cdf+=ndtr((middle-mu)/sigma)
        cdf/=len(means)
        low=np.where(cdf<.5,middle,low);high=np.where(cdf>=.5,middle,high)
    return (low+high)/2

class Model:
    def __init__(self,c,prep,center,scale,draws=None):
        self.c=dict(c);self.prep=prep;self.center=float(center);self.scale=float(scale);self.draws=draws or []
    def predict(self,x,parent):
        guard();parent=np.asarray(parent,float)
        if parent.shape!=(len(x),2) or not np.isfinite(parent[:,1]).all() or (parent[:,1]<=0).any():raise ValueError('Legal parent Time required')
        z=self.prep.transform(x);out=parent.copy()
        if self.draws:
            means=[];sigmas=[]
            for d in self.draws:
                guard();means.append(sum((tree_predict(t,z) for t in d['trees']),np.zeros(len(z))));sigmas.append(math.sqrt(d['sigma2']))
            q=mixture_median(means,sigmas)
        else:q=np.zeros(len(z))
        out[:,0]=np.maximum(self.center+self.scale*q,1e-6)
        if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Physical serving')
        return out
    def save(self,path):
        guard();v=dict(config=self.c,prep={k:(a.tolist() if isinstance(a,np.ndarray) else a) for k,a in self.prep.__dict__.items()},center=self.center,scale=self.scale,draws=self.draws)
        with open(path,'w',encoding='utf-8') as f:json.dump(v,f,allow_nan=False,separators=(',',':'))
    @classmethod
    def load(cls,path):
        guard()
        with open(path,encoding='utf-8') as f:v=json.load(f)
        p=Prep.__new__(Prep);p.__dict__.update(v['prep'])
        for k in ('center','scale','levels'):setattr(p,k,np.asarray(getattr(p,k),float))
        return cls(v['config'],p,v['center'],v['scale'],v['draws'])

def physical_metrics(y,p):
    mae=np.abs(y-p).mean(0);wmape=np.abs(y-p).sum(0)/y.sum(0)
    return dict(iron_mae_t=float(mae[0]),time_mae_min=float(mae[1]),wmape_sum=float(wmape.sum()),score=float(100-50*wmape.sum()))

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR fixed ownrefit')
    if set(config)-set(DEFAULTS):raise ValueError('Unknown recipe')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('migrate_cherry','veto_cherry') or any(c[k]!=v for k,v in DEFAULTS.items() if k!='arm'):raise ValueError('Fixed finite recipe')
    if type(seed) is not int or seed!=SEED:raise ValueError('Fixed integer seed')
    if selected_settings is not None:
        if any(selected_settings.get(k)!=v for k,v in c.items()):raise ValueError('Refit recipe changed')
        ep=selected_settings.get('epochs')
        if type(ep) is not int or ep not in [0]+list(range(c['burn_in'],c['max_epochs']+1,c['thin'])):raise ValueError('Frozen clock')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<16 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not np.isfinite(y[:,0]).all() or (y[:,0]<=0).any():raise ValueError('Own fit Iron domain')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner clock labels')
    prep=Prep(x,names);z=prep.transform(x);grid=make_grid(z,c)
    center=float(np.median(y[:,0]));scale=max(float(y[:,0].std()),1e-6);target=(y[:,0]-center)/scale
    model=Model(c,prep,center,scale);trees=[node(np.arange(len(x)),0,z,grid,c) for _ in range(c['trees'])]
    total=np.zeros(len(x));tau2=(.5/math.sqrt(c['trees']))**2
    alpha=3.;beta=2*max(float(target.var()),1e-8);sigma2=max(float(target.var()),1e-8)
    move_rng=np.random.default_rng(seed);leaf_rng=np.random.default_rng(seed+1);noise_rng=np.random.default_rng(seed+2);change_rng=np.random.default_rng(seed+3)
    curves=[];best=copy.deepcopy(model);best_value=float('inf');best_epoch=0;burn_hash=None;accepted=0;after=0;change_total=0
    budget=c['max_epochs'] if selection_y is not None else selected_settings['epochs']
    for epoch in range(budget+1):
        guard(callback);proposed=0;newaccepted=0;change_proposed=0;change_accepted=0
        if epoch:
            active=True # Both arms retain original grow/prune motion at every sweep.
            for j,t in enumerate(trees):
                guard(callback);old_prediction=tree_predict(t,z);residual=target-total+old_prediction
                t,info=structural_step(t,residual,sigma2,tau2,z,grid,c,move_rng,active);proposed+=info['proposed'];newaccepted+=info['accepted']
                if epoch>c['burn_in']:
                    t,ci=change_step(t,residual,sigma2,tau2,z,grid,c,change_rng,c['arm']=='migrate_cherry')
                    change_proposed+=ci['proposed'];change_accepted+=ci['accepted']
                for leaf in leaves(t):
                    mu,v,_=normal_stats(residual[leaf['rows']],sigma2,tau2);leaf['value']=float(leaf_rng.normal(mu,math.sqrt(v)))
                total=total-old_prediction+tree_predict(t,z);trees[j]=t
            residual=target-total
            sigma2=1/float(noise_rng.gamma(alpha+len(x)/2,1/(beta+.5*float(residual@residual))))
            if not math.isfinite(sigma2) or sigma2<=0:raise FloatingPointError('Sampled variance')
            accepted+=newaccepted;change_total+=change_accepted
            if epoch>c['burn_in']:after+=newaccepted
        checkpoint=epoch==0 or epoch>=c['burn_in'] and (epoch-c['burn_in'])%c['thin']==0
        if epoch==c['burn_in']:burn_hash=topology_hash(trees)
        if checkpoint and epoch:model.draws.append(dict(trees=[pack(t) for t in trees],sigma2=float(sigma2),sweep=epoch))
        # Before the first retained draw serving is own-fit median. Physical
        # curves separately expose sampled-chain fit error at every sweep.
        row=dict(epoch=epoch,cherry_proposals=change_proposed,cherry_accepted=change_accepted,cherry_accepted_total=change_total,posterior_clock_eligible=checkpoint,retained_draws=len(model.draws),sigma2=float(sigma2),topology_proposals=proposed,accepted_topology_steps=newaccepted,accepted_topology_steps_total=accepted,accepted_after_burn_in=after,chain_fit_iron_mae_t=float(np.mean(np.abs(center+scale*total-y[:,0]))),**{'fit_'+k:v for k,v in physical_metrics(y,model.predict(x,parent)).items()})
        # Fit Time labels enter reporting only, never posterior or clock.
        if selection_y is not None and checkpoint:
            m=physical_metrics(selection_y,model.predict(query_x,query_parent));row.update({'selection_'+k:v for k,v in m.items()})
            value=m['iron_mae_t']
            if value<best_value-1e-10:best_value=value;best_epoch=epoch;best=copy.deepcopy(model)
        curves.append(row)
    terminal_hash=topology_hash(trees)
    if c['arm']=='veto_cherry' and change_total:raise AssertionError('Veto changed cherry')
    if selection_y is not None:model=best
    else:best_epoch=budget
    diagnostics=dict(cherry_accepted_total=change_total,cherry_kernel='uniform eligible cherry and alternative rule; collapsed reversible MH; no delete-regrow intermediate',fit_rows=len(x),ownfit_Iron_center=center,ownfit_Iron_std=scale,target_units=dict(Iron='t',Time='min'),parent_Iron_used=False,parent_Time_copied=True,fit_Time_labels_used_for_posterior_or_clock=False,query_X_used_in_posterior=False,selection_labels_only_clock=True,training_objective='Gaussian likelihood+restricted tree/Gaussian leaf/inverse-Gamma variance priors; not physical MAE',serving='60-step bisection finite Gaussian-mixture predictive median then fixed positive clamp',posterior_convergence_claim=False,Particle_Gibbs=False,accepted_topology_steps=accepted,accepted_after_burn_in=after,burn_topology_sha256=burn_hash,terminal_topology_sha256=terminal_hash,selected_retained_draws=len(model.draws),selected_draw_sweeps=[d['sweep'] for d in model.draws],terminal_evidence_scope='topology/noise trajectory retained; selected model carries retained draws only')
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':best_epoch},curves=curves,diagnostics=diagnostics)
