"""Raw-target representation on A; frozen head estimation on E; swapped-role ensemble."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch
from whole_model import Net,Preprocessor,adapt,state_hash
from common import metric
torch.set_num_threads(1)

def roles(ids,seed):
    order=np.argsort(np.asarray(ids),kind='stable');rng=np.random.default_rng(seed+361)
    order=order[rng.permutation(len(order))]
    return order[::2],order[1::2]

def train_representation(x,y,seed,budget,pc=False):
    """Only A's raw22 and true raw targets. Parent channels and other role never enter."""
    pre=Preprocessor().fit(x);unit=np.asarray(y).mean(0)
    torch.manual_seed(seed);net=Net(len(pre.categories))
    initial=state_hash(net.state_dict());opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    target=torch.tensor(np.asarray(y)/unit,dtype=torch.float64)
    z,cat=pre.transform(x);events=[]
    for step in range(1,budget+1):
        net.train();opt.zero_grad(set_to_none=True);ps=[];aa=[]
        for start in range(0,len(x),128):
            p,a,d=net(z[start:start+128],cat[start:start+128],pc);ps.append(p);aa.append(a*len(p))
        phi=torch.cat(ps);w,f,deleted,lev=adapt(phi,target,.01)
        risk=(f-target).abs().mean();aux=sum(aa)/len(x);loss=risk+.01*aux
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
            raise ValueError('Role representation gradient')
        gn=float(torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]).norm())
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        events.append(dict(step=step,representation_rows=len(x),raw_target_only=True,
            representation_risk=float(risk.detach()),auxiliary=float(aux.detach()),gradient_norm=gn,
            source_unit_sha256=__import__('hashlib').sha256(unit.tobytes()).hexdigest()))
    net.eval()
    return dict(pre=pre,unit=unit,net=net,initial_sha256=initial,events=events)

def features(rep,x,pc=False):
    z,cat=rep['pre'].transform(x);ps=[]
    with torch.no_grad():
        for start in range(0,len(x),128):
            ps.append(rep['net'](z[start:start+128],cat[start:start+128],pc)[0].double())
    return torch.cat(ps)

def estimate(rep,x,y,origin,pc=False):
    phi=features(rep,x,pc);unit=rep['unit']
    if origin=='time':target=(y[:,1:2]-x[:,23:24])/unit[1]
    elif origin=='dual':target=(y-x[:,22:24])/unit
    else:target=y/unit
    w,fitp,deleted,lev=adapt(phi,torch.tensor(target,dtype=torch.float64),.01)
    rep['coefficients']=w.detach();rep['head_rows']=len(x);rep['head_leverage_max']=float(lev.max())
    return rep

def recommended_configs():
    return [dict(id=f'R_{origin}_{mode}',method='role_adaptation',line='role_adaptation',
        origin=origin,mechanism=mode,max_steps=400,checkpoints=[0,50,100,200,400],representation_seed=20261002)
        for origin in ('time','dual','direct')
        for mode in ('self_estimate','disjoint_estimate','disjoint_estimate_pc')]

class Model:
    def __init__(self,config):self.config=dict(config)
    def bind_ids(self,fit_ids,query_ids):
        f,q=np.asarray(fit_ids).copy(),np.asarray(query_ids).copy()
        if len(set(f))!=len(f) or len(set(q))!=len(q) or set(f)&set(q):raise ValueError('Actual roles')
        self.fit_ids,self.query_ids=f,q
    def decode(self,x,values):
        origin=self.config['origin'];v=np.asarray(values,float)
        if origin in ('time','dual'):
            p=np.asarray(x,float)[:,22:24].copy()
            if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Legal own FIT parent')
            if origin=='time':p[:,1]=np.maximum(p[:,1]+v[:,0],1e-6)
            else:p=np.maximum(p+v,1e-6)
            return p
        return np.maximum(v,1e-6)
    def predict(self,x):
        if self.steps==0 and self.config['origin']!='direct':
            return self.decode(x,np.zeros((len(x),1 if self.config['origin']=='time' else 2)))
        ps=[];origin=self.config['origin'];pc=self.config['mechanism'].endswith('_pc')
        for rep in self.representations:
            p=(features(rep,x,pc)@rep['coefficients']).numpy()
            ps.append(p*(rep['unit'][1] if origin=='time' else rep['unit']))
        return self.decode(x,np.mean(ps,axis=0))
    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if not hasattr(self,'fit_ids') or len(self.fit_ids)!=len(x) or len(x)<12:raise ValueError('Bound FIT')
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():
            raise ValueError('Official FIT')
        if self.config['origin']!='direct' and not np.isfinite(x[:,22:24]).all():raise ValueError('Lawful OOF')
        a,e=roles(self.fit_ids,seed)
        if set(self.fit_ids[a])&set(self.fit_ids[e]) or abs(len(a)-len(e))>1:raise ValueError('Disjoint equal-budget roles')
        self.role_ids=[self.fit_ids[a],self.fit_ids[e]]
        c=self.config;budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen step')
        points=sorted(set(c['checkpoints']) if fixed is None else {0,budget})
        points=[p for p in points if p<=budget];curves=[];stages=[];best=-float('inf');chosen=0;selected=None
        self.steps=0;pc=c['mechanism'].endswith('_pc');self_mode=c['mechanism']=='self_estimate'
        # Checkpoints train once incrementally; no repeated optimization from scratch per checkpoint.
        reps=[None,None];opts=[None,None]
        for branch,ix in enumerate((a,e)):
            torch.manual_seed(seed);pre=Preprocessor().fit(x[ix]);unit=y[ix].mean(0)
            net=Net(len(pre.categories))
            reps[branch]=dict(pre=pre,unit=unit,net=net,initial_sha256=state_hash(net.state_dict()))
            opts[branch]=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        def record(step):
            nonlocal best,chosen,selected
            for branch,(ix,jx) in enumerate(((a,e),(e,a))):
                rep=reps[branch];rep['net'].eval()
                estimate(rep,x[ix if self_mode else jx],y[ix if self_mode else jx],c['origin'],pc)
            self.representations=reps;self.steps=step;p=self.predict(x)
            row=dict(step=step,training=metric(y,p),source_role_counts=[len(a),len(e)],
                head_role_counts=[r['head_rows'] for r in reps],
                representation_state_hashes=[state_hash(r['net'].state_dict()) for r in reps],
                initial_state_hashes=[r['initial_sha256'] for r in reps],
                frozen_head_estimation=True,encoder_never_reads_other_role_targets=True,
                upstream_T2_not_end_to_end_label_role_honest=True,
                head_leverage_max=max(r['head_leverage_max'] for r in reps),
                floor_fraction=float(np.mean(p<=1e-6)))
            if fixed is None and selection is not None:
                row['selection']=metric(np.asarray(selection[1]),self.predict(selection[0]));score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:
                import copy
                best=score;chosen=step;selected=copy.deepcopy(reps)
        record(0)
        for step in range(1,budget+1):
            for branch,ix in enumerate((a,e)):
                rep=reps[branch];net=rep['net'];net.train();opt=opts[branch]
                z,cat=rep['pre'].transform(x[ix]);target=torch.tensor(y[ix]/rep['unit'],dtype=torch.float64)
                opt.zero_grad(set_to_none=True);ps=[];aux=[]
                for start in range(0,len(ix),128):
                    p,a0,d=net(z[start:start+128],cat[start:start+128],pc);ps.append(p);aux.append(a0*len(p))
                phi=torch.cat(ps);w,f,deleted,lev=adapt(phi,target,.01)
                risk=(f-target).abs().mean();loss=risk+.01*sum(aux)/len(ix)
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
                    raise ValueError('Role source gradient')
                gn=float(torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]).norm())
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                stages.append(dict(step=step,branch=branch,rows=len(ix),source_raw_target_only=True,
                    other_role_labels_absent_from_encoder=True,source_risk=float(risk.detach()),
                    gradient_norm=gn,representation_sha256=state_hash(net.state_dict())))
            if step in points:record(step)
        self.representations=selected;self.steps=chosen
        return dict(steps=chosen,curves=curves,stage_events=stages,
            parameters=sum(p.numel() for rep in selected for p in rep['net'].parameters()))

def create(config):return Model(config)
