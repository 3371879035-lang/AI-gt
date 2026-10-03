"""Fit-local additive origin plus bounded functional tensor-train Time graph.

Diagonal channel restriction is CP-style products. Full matrices learn channel
switches, at identical initial served function and optimizer/sample clock.
No parent Time in optimization; no query population defines any fit state.
"""
import os,ctypes,copy,hashlib,numbers,time
def available_gib():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM')
    return s.avail/2**30
if available_gib()<5.9:raise MemoryError('Preimport5.9GiB')
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,torch
from torch import nn
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)
DEFAULTS=dict(arm='transitions',max_epochs=400,patience=80)
RANK=6;BASIS=8;FLOOR=.001;FIT_SECONDS=1800
def guard(callback=None):
    if available_gib()<5:raise MemoryError('Runtime5GiB')
    if callback:callback()
def digest(net):return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
def validate(config,seed,settings=None):
    if set(config)-set(DEFAULTS):raise ValueError('Config')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('diagonal','transitions'):raise ValueError('Arm')
    if isinstance(seed,bool) or not isinstance(seed,numbers.Integral) or not 0<=seed<2**63:raise ValueError('Seed')
    for k,cap in [('max_epochs',400),('patience',80)]:
        if isinstance(c[k],bool) or not isinstance(c[k],numbers.Integral) or not 1<=c[k]<=cap:raise ValueError(k)
    if settings is not None:
        if set(settings)!=set(DEFAULTS)|{'epochs'} or any(settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Settings')
        if isinstance(settings['epochs'],bool) or not isinstance(settings['epochs'],numbers.Integral) or not 0<=settings['epochs']<=c['max_epochs']:raise ValueError('Epoch')
    return c
class Prep:
    def __init__(self,x,names):
        if len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:raise ValueError('Schema')
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=22 or len(a)<4:raise ValueError('Fit shape')
        self.names=list(names);self.cat=names.index('spout_no');self.num=[j for j in range(22) if j!=self.cat]
        z=a[:,self.num];self.median=np.nan_to_num(np.nanmedian(np.where(np.isfinite(z),z,np.nan),0));z=np.where(np.isfinite(z),z,self.median)
        self.lower=np.quantile(z,.01,axis=0);self.upper=np.quantile(z,.99,axis=0);self.span=np.maximum(self.upper-self.lower,1e-6)
        self.categories=[float(v) for v in sorted(set(a[np.isfinite(a[:,self.cat]),self.cat]))]
        if len(self.categories)+1>BASIS:raise ValueError('Categories')
        self.mean=self.packets(a).mean(0)
    def packets(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=22:raise ValueError('Query shape')
        z=a[:,self.num];z=np.where(np.isfinite(z),z,self.median);u=np.clip((z-self.lower)/self.span,0,1)*(BASIS-1)
        q=np.zeros((len(a),22,BASIS),np.float64);q[:,:21]=np.maximum(1-np.abs(u[:,:,None]-np.arange(BASIS)),0)
        lookup={v:j for j,v in enumerate(self.categories)}
        for i,v in enumerate(a[:,self.cat]):q[i,21,lookup.get(v,len(self.categories))]=1
        return q
    def transform(self,x):return self.packets(x)-self.mean
    def diagnostics(self,x):
        a=np.asarray(x,float);z=a[:,self.num];finite=np.isfinite(z)
        return dict(rows=len(a),support_clip_fraction=float(((z<self.lower)|(z>self.upper))[finite].mean()),missing_fraction=float((~finite).mean()),fit_only_support=True,nominal_unknown_fraction=float(np.mean([v not in self.categories for v in a[:,self.cat]])))
    def state(self):return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in self.__dict__.items()}
def additive_origin(q,y,callback=None):
    """Fixed24 IRLS solves of smooth LAD+ridge; no LP optimality claim."""
    n=len(q);d=np.column_stack((np.ones(n),q.reshape(n,-1)));pen=np.eye(d.shape[1])*.01;pen[0,0]=1e-8
    beta=np.linalg.solve(d.T@d/n+pen,d.T@y/n);curve=[]
    for step in range(24):
        guard(callback);r=d@beta-y;w=1/np.sqrt(r*r+.05**2);beta=np.linalg.solve(d.T@(w[:,None]*d)/n+pen,d.T@(w*y)/n)
        curve.append(dict(step=step+1,normalized_fit_mae=float(np.abs(d@beta-y).mean()),smooth_lad_ridge=float(np.sqrt((d@beta-y)**2+.05**2).mean()+.5*beta@pen@beta)))
    return beta,curve
class Net(nn.Module):
    def __init__(self,beta):
        super().__init__();self.main=nn.Parameter(torch.tensor(beta,dtype=torch.float64));self.core=nn.Parameter(torch.zeros(22,BASIS,RANK,RANK,dtype=torch.float64));self.out=nn.Parameter(torch.zeros(RANK,dtype=torch.float64))
        with torch.no_grad():
            for j in range(RANK):self.core[:,:,j,j].normal_(0,.12)
        left=torch.randn(RANK,dtype=torch.float64);left=left/left.norm();self.register_buffer('left',left)
    def mask(self,arm):return torch.ones((RANK,RANK),dtype=torch.float64) if arm=='transitions' else torch.eye(RANK,dtype=torch.float64)
    def factors(self,q,arm):
        raw=torch.einsum('bfk,fkij->bfij',q,self.core);scale=torch.eye(RANK,dtype=torch.float64)*.1+(1-torch.eye(RANK,dtype=torch.float64))*(.1/RANK)
        return torch.eye(RANK,dtype=torch.float64)+torch.tanh(raw)*scale*self.mask(arm)
    def components(self,q,arm):
        factors=self.factors(q,arm);v=self.left.expand(len(q),-1)
        for f in range(22):v=torch.bmm(v[:,None,:],factors[:,f]).squeeze(1)
        features=v-self.left
        additive=self.main[0]+q.reshape(len(q),-1)@self.main[1:]
        return additive,features@self.out,features
    def forward(self,q,arm):a,t,_=self.components(q,arm);return a+t
class Model:
    def __init__(self,net,prep,c,center,scale,parent_only=False):self.net=net;self.prep=prep;self.c=c;self.center=center;self.scale=scale;self.parent_only=parent_only
    def raw_predict(self,x):
        if self.net is None:raise ValueError('Parent-only model has no private Time function')
        self.net.eval();values=[]
        with torch.no_grad():
            q=self.prep.transform(x)
            for start in range(0,len(q),256):values.append(self.net(torch.from_numpy(q[start:start+256]),self.c['arm']).numpy())
        return self.center+self.scale*np.concatenate(values)
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float)
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Parent')
        out=p.copy()
        if not self.parent_only:out[:,1]=np.maximum(self.raw_predict(x),FLOOR)
        if not np.isfinite(out).all():raise FloatingPointError('Served function')
        return out
    def diagnostics(self,x):
        if self.net is None:return dict(parent_only=True,fit_rows=0,optimizer_epochs=0)
        q=torch.from_numpy(self.prep.transform(x[:min(len(x),256)]));raw=self.raw_predict(x)
        with torch.no_grad():
            a,t,_=self.net.components(q,self.c['arm']);f=self.net.factors(q,self.c['arm']);off=self.net.core*(1-torch.eye(RANK,dtype=torch.float64));rowbound=f.abs().sum(-1).max()
        return dict(parent_only=self.parent_only,fit_rows=getattr(self,'fit_rows',None),clamp_fraction=float((raw<FLOOR).mean()),raw_min=float(raw.min()),raw_max=float(raw.max()),interaction_rms_min=float(t.square().mean().sqrt()*self.scale),additive_rms_normalized=float(a.square().mean().sqrt()),offdiagonal_raw_norm=float(off.norm()),factor_absolute_rowsum_max=float(rowbound),core_saturation_fraction=float((torch.abs(torch.einsum('bfk,fkij->bfij',q,self.net.core))>3).double().mean()),prep=self.prep.diagnostics(x),parent_Time_used_for_training=False,query_fit=False)
    def save(self,path):
        torch.save(dict(state=None if self.net is None else self.net.state_dict(),prep=None if self.prep is None else self.prep.state(),c=self.c,center=self.center,scale=self.scale,parent_only=self.parent_only,fit_rows=getattr(self,'fit_rows',0),source_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest()),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=True)
        if v.pop('source_sha256')!=hashlib.sha256(open(__file__,'rb').read()).hexdigest():raise ValueError('Model source identity')
        state=v.pop('state');p=v.pop('prep');rows=v.pop('fit_rows');prep=None;net=None
        if p is not None:
            prep=Prep.__new__(Prep);prep.__dict__.update(p)
            for k in ('median','lower','upper','span','mean'):setattr(prep,k,np.array(getattr(prep,k)))
            with torch.random.fork_rng(devices=[]):net=Net(np.zeros(1+22*BASIS));net.load_state_dict(state)
        model=cls(net,prep,**v);model.fit_rows=rows;return model
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback);tick=time.monotonic();c=validate(config,seed,selected_settings)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR ownrefit')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Fit labels')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner labels')
    curves=[];best=float('inf');selected=0;snapshot=None;stale=0;updates=0;optimizer_steps=0
    def observe(epoch,model,stage):
        nonlocal best,selected,snapshot,stale
        p=model.predict(x,parent);row=dict(epoch=epoch,stage=stage,fit_time_mae_min=float(abs(p[:,1]-y[:,1]).mean()),optimizer_epochs=updates,optimizer_steps=optimizer_steps)
        if selection_y is not None:
            risk=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=risk
            if risk<best-1e-9:best=risk;selected=epoch;snapshot=None if model.net is None else copy.deepcopy(model.net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
    with threadpool_limits(limits=1),torch.random.fork_rng(devices=[]):
        prep=Prep(x,names);q=prep.transform(x);center=float(np.median(y[:,1]));scale=max(float(np.std(y[:,1])),1e-3);target=(y[:,1]-center)/scale
        beta,origin=additive_origin(q,target,callback);torch.manual_seed(int(seed));net=Net(beta);initial=digest(net);model=Model(net,prep,c,center,scale);model.fit_rows=len(x);observe(0,model,'fit_only_additive_origin');natural_initial=float(curves[-1].get('selection_time_mae_min',curves[-1]['fit_time_mae_min']))
        tx=torch.from_numpy(q);truth=torch.from_numpy(y[:,1]);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0003);rng=np.random.default_rng(int(seed)+701)
        desired=c['max_epochs'] if selected_settings is None else selected_settings['epochs']
        # Patience is against this graph's best epoch, not against stronger parent.
        natural_best=natural_initial;natural_stale=0;natural_epoch=0
        for epoch in range(1,desired+1):
            guard(callback)
            if time.monotonic()-tick>FIT_SECONDS:raise TimeoutError('Fixed1800s fit cap; no retry')
            net.train();order=rng.permutation(len(x));gradient=[]
            for start in range(0,len(x),128):
                ids=order[start:start+128];opt.zero_grad(set_to_none=True);raw=center+scale*net(tx[ids],c['arm']);loss=(raw.clamp_min(FLOOR)-truth[ids]).abs().mean()/scale
                if not torch.isfinite(loss):raise FloatingPointError('Loss')
                loss.backward();gradient.append(float(net.core.grad.norm()));nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();optimizer_steps+=1
            updates+=1;observe(epoch,model,'matrix_product_fit');curves[-1]['core_gradient_norm_max']=max(gradient)
            if c['arm']=='diagonal' and float((net.core*(1-torch.eye(RANK,dtype=torch.float64))).norm())!=0:raise ValueError('Control transition changed')
            if selection_y is not None:
                value=curves[-1]['selection_time_mae_min']
                if value<natural_best-1e-9:natural_best=value;natural_stale=0;natural_epoch=epoch
                else:natural_stale+=1
                if natural_stale>=c['patience']:break
        learned=Model(copy.deepcopy(net),prep,c,center,scale);learned.fit_rows=len(x)
        if selection_y is None:selected=selected_settings['epochs']
        else:net.load_state_dict(snapshot)
        diagnostics=dict(actual_origin_solves=25,actual_origin_IRLS_solves=24,actual_origin_ridge_initializations=1,origin_algorithm='one ridge initialization plus24 smooth LAD+ridge IRLS solves, not certified LP',optimizer_epochs=updates,optimizer_steps=optimizer_steps,learned_models_initialized=1,initial_net_sha256=initial,natural_best_inner_min=natural_best if selection_y is not None else None,natural_best_epoch=natural_epoch if selection_y is not None else None,learned_domains=model.diagnostics(query_x),fit_only_state=prep.state(),center_min=center,scale_min=scale,fit_rows=len(x),learned_final_net_sha256=digest(learned.net),seconds=time.monotonic()-tick)
        return dict(model=model,learned_model=learned,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':selected},curves=curves,diagnostics=diagnostics,origin_curve=origin)
