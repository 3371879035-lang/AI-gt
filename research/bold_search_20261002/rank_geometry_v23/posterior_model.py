"""Finite FIT-only Bayesian additive trees with exact grow/prune MH ratios.

Borrow BART equations, not its full implementation or convergence guarantees.
The prior is truncated by depth/support and is uniform on feasible cut pairs.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import copy
import hashlib
import pickle
import numpy as np
from scipy.special import ndtr
from scipy.stats import chi2
from threadpoolctl import threadpool_limits


def metric(y,p):
    w=np.abs(np.asarray(y)-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))


def validate(x,residual):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=24 or not np.isfinite(x[:,:22]).all():raise ValueError('Official22+two legal parent slots')
    if residual and (not np.isfinite(x[:,22:]).all() or (x[:,22:]<=0).any()):raise ValueError('Finite positive legal parents')
    return x


def digest(value):return hashlib.sha256(pickle.dumps(value,protocol=4)).hexdigest()


def leaf_log_marginal(residual,sigma2,tau2):
    r=np.asarray(residual,float);n=len(r)
    if sigma2<=0 or tau2<=0:raise ValueError('Positive variances')
    return float(-.5*n*np.log(2*np.pi*sigma2)-.5*(r@r)/sigma2
        -.5*np.log1p(n*tau2/sigma2)+.5*tau2*r.sum()**2/(sigma2*(sigma2+n*tau2)))


def leaf_conditional(residual,sigma2,tau2):
    r=np.asarray(residual,float);variance=1/(len(r)/sigma2+1/tau2)
    return float(variance*r.sum()/sigma2),float(variance)


def replace(tree,path,value):
    if not path:return value
    cut,left,right=tree
    return (cut,replace(left,path[1:],value),right) if path[0]==0 else (cut,left,replace(right,path[1:],value))


def traverse(tree):
    nodes=[]
    def visit(t,path):
        nodes.append((path,t))
        if t is not None:visit(t[1],path+(0,));visit(t[2],path+(1,))
    visit(tree,());return nodes


class Geometry:
    def __init__(self,x,max_depth=4,min_leaf=16,cut_count=16):
        self.x=np.asarray(x,float);self.max_depth=int(max_depth);self.min_leaf=int(min_leaf)
        self.cuts=[]
        for feature in range(self.x.shape[1]):
            values=np.unique(self.x[:,feature])
            if len(values)<2:continue
            places=np.unique(np.linspace(0,len(values)-2,min(cut_count,len(values)-1)).astype(int))
            self.cuts.extend((feature,float(values[k]+(values[k+1]-values[k])/2)) for k in places)
        self.masks=np.asarray([self.x[:,f]<=v for f,v in self.cuts],bool).reshape(len(self.cuts),len(x))
        self.cache={}

    def options(self,indices,depth):
        if depth>=self.max_depth or len(indices)<2*self.min_leaf or not len(self.cuts):return ()
        key=indices.tobytes()
        if key not in self.cache:
            counts=self.masks[:,indices].sum(1)
            self.cache[key]=tuple(np.flatnonzero((counts>=self.min_leaf)&(len(indices)-counts>=self.min_leaf)).tolist())
        return self.cache[key]

    def states(self,tree):
        result={}
        def visit(t,path,indices):
            options=self.options(indices,len(path));result[path]=(t,indices,options)
            if t is not None:
                if t[0] not in options:raise ValueError('Invalid FIT-supported split')
                mask=self.masks[t[0],indices]
                visit(t[1],path+(0,),indices[mask]);visit(t[2],path+(1,),indices[~mask])
        visit(tree,(),np.arange(len(self.x)));return result

    def info(self,tree):
        states=self.states(tree)
        grow=[p for p,(t,_,opts) in states.items() if t is None and opts]
        prune=[p for p,(t,_,_) in states.items() if t is not None and t[1] is None and t[2] is None]
        return states,grow,prune

    def log_prior(self,tree):
        value=0.
        for path,(t,_,options) in self.states(tree).items():
            split=.95/(1+len(path))**2 if options else 0.
            value+=np.log(split)-np.log(len(options)) if t is not None else np.log1p(-split)
        return float(value)

    def log_likelihood(self,tree,residual,sigma2,tau2):
        return float(sum(leaf_log_marginal(residual[idx],sigma2,tau2) for t,idx,_ in self.states(tree).values() if t is None))

    def proposals(self,tree):
        states,grow,prune=self.info(tree);out=[]
        if not grow and not prune:return [(tree,1.)]
        pg=.5 if grow and prune else float(bool(grow));pp=1-pg
        for path in grow:
            options=states[path][2]
            for cut in options:out.append((replace(tree,path,(cut,None,None)),pg/len(grow)/len(options)))
        for path in prune:out.append((replace(tree,path,None),pp/len(prune)))
        return out

    def proposal_probability(self,tree,candidate):
        # Only used for numerical tiny checks; runtime uses explicit chosen move.
        return float(sum(p for t,p in self.proposals(tree) if t==candidate))

    def move(self,tree,residual,sigma2,tau2,rng):
        states,grow,prune=self.info(tree)
        if not grow and not prune:return tree,dict(kind='stay',accepted=False,log_acceptance_ratio=0.)
        pg=.5 if grow and prune else float(bool(grow))
        if rng.random()<pg:
            kind='grow';path=grow[int(rng.integers(len(grow)))];options=states[path][2]
            cut=options[int(rng.integers(len(options)))];candidate=replace(tree,path,(cut,None,None))
            forward=pg/len(grow)/len(options)
            _,new_grow,new_prune=self.info(candidate)
            pp_new=.5 if new_grow and new_prune else float(bool(new_prune))
            reverse=pp_new/len(new_prune)
        else:
            kind='prune';path=prune[int(rng.integers(len(prune)))];cut=states[path][0][0]
            candidate=replace(tree,path,None);forward=(1-pg)/len(prune)
            new_states,new_grow,new_prune=self.info(candidate)
            pg_new=.5 if new_grow and new_prune else float(bool(new_grow))
            if cut not in new_states[path][2]:raise ValueError('Reverse move absent')
            reverse=pg_new/len(new_grow)/len(new_states[path][2])
        ratio=(self.log_prior(candidate)+self.log_likelihood(candidate,residual,sigma2,tau2)
            -self.log_prior(tree)-self.log_likelihood(tree,residual,sigma2,tau2)+np.log(reverse/forward))
        accepted=bool(np.log(max(float(rng.random()),np.finfo(float).tiny))<min(0.,ratio))
        return candidate if accepted else tree,dict(kind=kind,accepted=accepted,log_acceptance_ratio=float(ratio))

    def leaf_draw(self,tree,residual,sigma2,tau2,rng):
        values={};prediction=np.empty(len(self.x))
        for path,(t,indices,_) in self.states(tree).items():
            if t is not None:continue
            mean,variance=leaf_conditional(residual[indices],sigma2,tau2)
            value=float(rng.normal(mean,np.sqrt(variance)));values[path]=value;prediction[indices]=value
        return values,prediction


def tree_predict(x,tree,values,cuts):
    output=np.empty(len(x))
    def visit(t,path,indices):
        if t is None:output[indices]=values[path];return
        f,cut=cuts[t[0]];mask=x[indices,f]<=cut
        visit(t[1],path+(0,),indices[mask]);visit(t[2],path+(1,),indices[~mask])
    visit(tree,(),np.arange(len(x)));return output


def mixture_median(functions,sigmas):
    f=np.asarray(functions,float);s=np.asarray(sigmas,float)[:,None]
    if f.ndim!=2 or s.shape[0]!=len(f) or not np.isfinite(f).all() or not np.isfinite(s).all() or (s<=0).any():raise ValueError('Finite Gaussian mixture')
    lower=np.min(f-12*s,axis=0);upper=np.max(f+12*s,axis=0)
    for _ in range(60):
        middle=(lower+upper)/2;cdf=ndtr((middle-f)/s).mean(0)
        lower=np.where(cdf<.5,middle,lower);upper=np.where(cdf>=.5,middle,upper)
    median=(lower+upper)/2
    if np.max(np.abs(ndtr((median-f)/s).mean(0)-.5))>1e-10:raise ValueError('Predictive median CDF failed')
    return median


class Chain:
    def __init__(self,x,y,settings,seed,fixed_topology=False):
        self.settings=dict(settings);self.center=float((y.min()+y.max())/2)
        self.width=max(float(y.max()-y.min()),1e-9);target=(y-self.center)/self.width
        self.geometry=Geometry(x,settings['max_depth'],settings['min_leaf'],settings['cut_count'])
        self.cuts=self.geometry.cuts;self.seed=seed;self.fixed_topology=fixed_topology
        m=settings['trees'];tau2=(.5/(2*np.sqrt(m)))**2
        nu=3.;sigmahat2=max(float(np.var(target,ddof=1)),1e-8)
        lam=sigmahat2*float(chi2.ppf(.1,nu))/nu
        rng=np.random.default_rng(seed);sigma2=sigmahat2
        trees=[None]*m;values=[{():0.} for _ in trees];parts=np.zeros((m,len(x)));total=parts.sum(0)
        burn=settings['burn'];retain=settings['retain'];thin=settings['thin'];sweeps=burn+retain*thin
        self.draws=[];self.sigmas=[];self.trajectory=[];self.burn_state_sha256=None
        for sweep in range(1,sweeps+1):
            accepted=grows=prunes=proposed=0;old=total.copy();max_gap=0.
            for j in range(m):
                partial=target-(total-parts[j])
                if not fixed_topology or sweep<=burn:
                    trees[j],event=self.geometry.move(trees[j],partial,sigma2,tau2,rng)
                    proposed+=int(event['kind']!='stay');accepted+=int(event['accepted'])
                    grows+=int(event['accepted'] and event['kind']=='grow');prunes+=int(event['accepted'] and event['kind']=='prune')
                values[j],new=self.geometry.leaf_draw(trees[j],partial,sigma2,tau2,rng)
                total+=new-parts[j];parts[j]=new
            max_gap=float(np.max(np.abs(total-parts.sum(0))))
            if max_gap>1e-10:raise RuntimeError('Partial residual sum lost')
            rss=float(np.sum((target-total)**2));sigma2=float((nu*lam+rss)/rng.chisquare(nu+len(x)))
            if not np.isfinite(sigma2) or sigma2<=0:raise RuntimeError('Invalid variance draw')
            if sweep==burn:self.burn_state_sha256=digest((trees,values,sigma2,rng.bit_generator.state))
            if sweep>burn and (sweep-burn)%thin==0:
                self.draws.append(copy.deepcopy((trees,values)));self.sigmas.append(float(np.sqrt(sigma2)))
            self.trajectory.append(dict(sweep=sweep,accepted_moves=accepted,proposed_moves=proposed,
                actual_grows=grows,actual_prunes=prunes,leaf_count=sum(t is None for tree in trees for _,t in traverse(tree)),
                sigma_original_units=float(np.sqrt(sigma2)*self.width),FIT_MAE_original_units=float(np.mean(np.abs(target-total))*self.width),
                FIT_function_change_RMS=float(np.sqrt(np.mean((total-old)**2))*self.width),partial_sum_max_error=max_gap,
                topology_frozen=fixed_topology and sweep>burn,retained_draws=len(self.draws)))
        if len(self.draws)!=retain:raise RuntimeError('Prespecified posterior bank incomplete')
        self.bank_sha256=digest((self.cuts,self.draws,self.sigmas,self.center,self.width))
        self.prior=dict(tau2=tau2,nu=nu,lambda_=lam,FIT_center=self.center,FIT_width=self.width,
            FIT_calibrated_prior=True,uniform_feasible_cut_pairs=True)
        # The transient geometry contains FIT features/cache, not a deployment dependency.
        del self.geometry

    def functions(self,x):
        x=np.asarray(x,float)
        return np.asarray([sum((tree_predict(x,t,v,self.cuts) for t,v in zip(trees,values)),np.zeros(len(x)))
            for trees,values in self.draws])*self.width+self.center

    def decode(self,x,decoder):
        functions=self.functions(x)
        if decoder=='mean':return functions.mean(0)
        if decoder=='last':return functions[-1].copy()
        if decoder=='predictive_median':return mixture_median(functions,np.asarray(self.sigmas)*self.width)
        raise ValueError('Unknown fixed decoder')


DEFAULT=dict(trees=50,burn=64,retain=64,thin=2,max_depth=4,min_leaf=16,cut_count=16)


class PosteriorTrees:
    def __init__(self,cfg):
        self.cfg=dict(cfg);self.residual=cfg['origin']=='residual';self.decoder=cfg['decoder']
        self.settings=dict(DEFAULT,**cfg.get('sampler',{}));self.chains=[]

    def predict(self,x):
        x=validate(x,self.residual)
        if not self.chains:return x[:,22:].copy() if self.residual else np.broadcast_to(self.initial,(len(x),2)).copy()
        p=np.column_stack([chain.decode(x[:,:22],self.decoder) for chain in self.chains])
        if self.residual:return np.column_stack((x[:,22],np.maximum(x[:,23]+p[:,0],1e-6)))
        return np.maximum(p,1e-6)

    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        with threadpool_limits(limits=1):return self._fit(x,y,selection,fixed,seed)

    def _fit(self,x,y,selection,fixed,seed):
        x=validate(x,self.residual);y=np.asarray(y,float)
        if y.shape!=(len(x),2) or len(x)<8 or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Official positive FIT targets')
        maximum=int(self.cfg.get('max_steps',1) if fixed is None else fixed)
        if maximum not in (0,1):raise ValueError('Only completed finite posterior bank')
        active=selection if fixed is None else None;self.chains=[];self.initial=np.median(y,axis=0)
        curves=[];events=[];best=-np.inf;saved=None;chosen=maximum
        if active is not None:
            sx,sy=active;sx=validate(sx,self.residual);sy=np.asarray(sy,float)
            if sy.shape!=(len(sx),2) or not np.isfinite(sy).all() or (sy<=0).any():raise ValueError('Selection schema')
        def checkpoint(step,diagnostics):
            nonlocal best,saved,chosen
            p=self.predict(x);row=dict(step=step,training=metric(y,p),diagnostics=diagnostics,
                original_Iron_exact=bool(np.array_equal(p[:,0],x[:,22])) if self.residual else None,
                FIT_floor_fraction=float((p<=1e-6).mean()),origin=self.cfg['origin'],decoder=self.decoder)
            if active is not None:
                row['selection']=metric(sy,self.predict(sx));row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                if row['selection']['score']>best:best=row['selection']['score'];chosen=step;saved=copy.deepcopy(self.chains)
            curves.append(row)
        checkpoint(0,[])
        if maximum:
            targets=(y[:,1]-x[:,23])[:,None] if self.residual else y
            diagnostics=[]
            for j in range(targets.shape[1]):
                chain=Chain(x[:,:22],targets[:,j],self.settings,seed+j*170003,self.cfg['topology']=='fixed_after_burn')
                self.chains.append(chain)
                f=chain.functions(x[:,:22]);series=f.mean(1)
                lag=float(np.corrcoef(series[:-1],series[1:])[0,1]) if len(series)>2 and np.std(series)>1e-14 else None
                diagnostics.append(dict(target=j,bank_sha256=chain.bank_sha256,burn_state_sha256=chain.burn_state_sha256,
                    retained_draws=len(chain.draws),complete_sweeps=len(chain.trajectory),sampler_settings=chain.settings,
                    actual_accepted_moves=sum(t['accepted_moves'] for t in chain.trajectory),
                    actual_grows=sum(t['actual_grows'] for t in chain.trajectory),actual_prunes=sum(t['actual_prunes'] for t in chain.trajectory),
                    posterior_FIT_function_std_mean=float(f.std(0).mean()),mean_function_lag1=lag,
                    chain_convergence_claimed=False,irreducible_noise_floor_claimed=False,
                    same_bank_final_draw_FIT=metric(y,np.column_stack((x[:,22],np.maximum(x[:,23]+f[-1],1e-6)))) if self.residual else None))
                events.extend(dict(target=j,**row) for row in chain.trajectory)
            checkpoint(1,diagnostics)
        if saved is not None:self.chains=saved
        self.chosen=chosen
        return dict(steps=chosen,curves=curves,stage_events=events,parameters=sum(sum(sum(len(v) for v in values) for _,values in c.draws) for c in self.chains),
            fixed_ignores_selection=fixed is not None,selection_labels_in_optimizer=False,
            external_weights_used=False,no_teacher_or_data_files_read=True,direct_origin_reads_baseline_slots=False,
            finite_chain_is_not_posterior_convergence_proof=True,one_cpu_thread=True)


def create(cfg):return PosteriorTrees(cfg)


def recommended_configs():
    c=dict(method='posterior_additive_trees',max_steps=1)
    return [dict(c,id='B_time_mean',origin='residual',decoder='mean',topology='moving'),
        dict(c,id='B_time_last',origin='residual',decoder='last',topology='moving'),
        dict(c,id='B_time_fixed',origin='residual',decoder='mean',topology='fixed_after_burn'),
        dict(c,id='B_time_predictive_median',origin='residual',decoder='predictive_median',topology='moving'),
        dict(c,id='B_direct_mean',origin='direct',decoder='mean',topology='moving'),
        dict(c,id='B_direct_predictive_median',origin='direct',decoder='predictive_median',topology='moving')]
