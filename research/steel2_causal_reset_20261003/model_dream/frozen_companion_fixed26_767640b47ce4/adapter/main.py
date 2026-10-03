"""Fit-local adapter for the physical-companion pooled graph; no official IO."""
import os,ctypes,copy,hashlib,importlib.util,pathlib,json
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.avail/2**30
if free()<5.9:raise MemoryError('Preimport reserve5.9GiB')
import numpy as np
import torch
torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass
GRAPH=pathlib.Path(__file__).resolve().parent.parent/'source.py'
GRAPH_SHA=hashlib.sha256(GRAPH.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('_physical_companion_graph',GRAPH);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
DEFAULTS=dict(arm='detached_companion',width=48,neighbors=32,max_epochs=180,patience=25,batch_size=128,lr=.001,weight_decay=.001,gradient_clip_norm=5.)
def guard(callback=None):
    if free()<5:raise MemoryError('Runtime reserve5GiB')
    h=pathlib.Path(__file__).resolve().parent
    if (h/'STOP').exists() or (h.parent.parents[1]/'STOP').exists():raise RuntimeError('Owned STOP')
    if callback:callback()

class Prep:
    def __init__(self,x,names):
        self.names=list(names)
        if len(self.names)!=22 or len(set(self.names))!=22 or 'spout_no' not in self.names:raise ValueError('Official22field schema')
        a=np.asarray(x,float);self.cat=self.names.index('spout_no');self.numeric=[i for i in range(22) if i!=self.cat]
        self.center=np.nanmedian(np.where(np.isfinite(a),a,np.nan),axis=0);self.center=np.nan_to_num(self.center)
        filled=np.where(np.isfinite(a),a,self.center);self.scale=np.maximum(filled.std(0),1e-6)
        self.levels=np.unique(filled[:,self.cat]).tolist()
        z=(filled[:,self.numeric]-self.center[self.numeric])/self.scale[self.numeric]
        self.knots=np.quantile(z,np.linspace(0,1,5),axis=0).T
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=22:raise ValueError('Field width')
        filled=np.where(np.isfinite(a),a,self.center)
        z=np.clip((filled[:,self.numeric]-self.center[self.numeric])/self.scale[self.numeric],-8,8)
        ramps=np.clip((z[:,:,None]-self.knots[None,:,:-1])/np.maximum(self.knots[:,1:]-self.knots[:,:-1],1e-5)[None],0,1)
        numeric=np.concatenate((z[:,:,None],ramps),2).reshape(len(a),-1)
        cats=np.zeros((len(a),len(self.levels)+1));lookup={v:i for i,v in enumerate(self.levels)}
        for i,v in enumerate(filled[:,self.cat]):cats[i,lookup.get(v,len(self.levels))]=1
        return np.concatenate((numeric,cats),1).astype('float32')
    def fingerprint(self):
        return hashlib.sha256(json.dumps({k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in self.__dict__.items()},sort_keys=True).encode()).hexdigest()

def validated_config(config):
    if set(config)!=set(DEFAULTS):raise ValueError('Exact serialized config fields required')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('detached_companion','shared_companion'):raise ValueError('Arm')
    if any(c[k]!=DEFAULTS[k] for k in DEFAULTS if k!='arm'):raise ValueError('Frozen recipe changed')
    return c

def digest(net):return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()

class Model:
    def __init__(self,prep,net,c,memory,labels,center,scale,epoch):
        self.prep=prep;self.net=net;self.c=c;self.memory=memory;self.labels=labels;self.center=float(center);self.scale=float(scale);self.epoch=int(epoch)
    def predict(self,x,parent,exclude=None,raw=False):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Legal positive matched parent')
        if self.epoch==0:return (p,np.zeros(len(x))) if raw else p
        z=self.prep.transform(x);self.net.eval();correction=[]
        with torch.no_grad():
            for start in range(0,len(x),128):
                guard();ex=None if exclude is None else torch.from_numpy(np.asarray(exclude[start:start+128],bool))
                out=self.net(torch.from_numpy(z[start:start+128]),torch.from_numpy(self.memory),torch.from_numpy(self.labels),ex)
                correction.extend((self.scale*out[:,0].numpy().astype('float64')).tolist())
        correction=np.asarray(correction);p[:,1]=np.maximum(p[:,1]+correction,1e-6)
        if not np.isfinite(p).all():raise FloatingPointError('Nonfinite prediction')
        return (p,correction) if raw else p
    def save(self,path):
        guard();torch.save(dict(prep=self.prep.__dict__,state=self.net.state_dict(),config=self.c,memory=self.memory,labels=self.labels,center=self.center,scale=self.scale,epoch=self.epoch,graph_sha256=GRAPH_SHA),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False)
        if v['graph_sha256']!=GRAPH_SHA:raise ValueError('Cold graph source drift')
        c=validated_config(v['config'])
        if isinstance(v['epoch'],bool) or int(v['epoch'])!=v['epoch'] or not 0<=int(v['epoch'])<=180:raise ValueError('Cold epoch cap')
        prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);net=g.PhysicalCompanionNet(v['memory'].shape[1],v['config']['width'],v['config']['neighbors'],v['config']['arm']=='shared_companion');net.load_state_dict(v['state'])
        return cls(prep,net,v['config'],v['memory'],v['labels'],v['center'],v['scale'],v['epoch'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR fixed ownrefit settings')
    c=validated_config({**DEFAULTS,**config})
    if isinstance(seed,bool) or int(seed)!=seed:raise ValueError('Integer seed required')
    if int(seed)!=2026100307:raise ValueError('Frozen seed changed')
    if selected_settings is not None:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Refit recipe drift')
        if isinstance(selected_settings['epochs'],bool) or int(selected_settings['epochs'])!=selected_settings['epochs'] or not 0<=int(selected_settings['epochs'])<=180:raise ValueError('Refit cap')
    x=np.asarray(x,float);y=np.asarray(y,float);parent=np.asarray(parent,float)
    if not 2<=len(x)<=4096 or y.shape!=(len(x),2) or parent.shape!=y.shape or not np.isfinite(y).all() or (y<=0).any() or not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Fit boundary')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner metric labels')
    guard(callback);torch.manual_seed(int(seed));rng=np.random.default_rng(int(seed));prep=Prep(x,names);memory=prep.transform(x)
    center=float(np.median(y[:,1]));scale=max(float(y[:,1].std()),1e-3);labels=((y[:,1:2]-center)/scale).astype('float32')
    net=g.PhysicalCompanionNet(memory.shape[1],c['width'],c['neighbors'],c['arm']=='shared_companion');initial=digest(net);initial_state=copy.deepcopy(net.state_dict())
    model=Model(prep,net,c,memory,labels,center,scale,0);opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    tx=torch.from_numpy(memory);tl=torch.from_numpy(labels);truth=torch.tensor(y[:,1],dtype=torch.float64);origin=torch.tensor(parent[:,1],dtype=torch.float64)
    budget=180 if selection_y is not None else int(selected_settings['epochs']);curves=[];best=float('inf');chosen=0;state=copy.deepcopy(net.state_dict());stale=0;updates=0;max_grad=0.;orders=[];gradient_route=[];auxiliary_gradient_probe_vjps=0;branch_gradient_max={k:0. for k in ('encoder','key','label','transfer','decoder','companion')}
    for epoch in range(budget+1):
        guard(callback);model.epoch=epoch;pred,corr=model.predict(x,parent,exclude=np.eye(len(x),dtype=bool),raw=True)
        row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(pred[:,1]-y[:,1]).mean()),optimizer_updates=updates,fit_self_support_labels_excluded=True,mean_abs_correction_min=float(np.abs(corr).mean()),fit_floor_count=int(((parent[:,1]+corr)<1e-6).sum()))
        if selection_y is not None:
            value=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=value
            if value<best-1e-10:best=value;chosen=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if epoch==budget or (selection_y is not None and stale>=25):break
        order=rng.permutation(len(x));orders.append(hashlib.sha256(order.astype('int64').tobytes()).hexdigest());net.train()
        for start in range(0,len(x),128):
            guard(callback);idx=order[start:start+128];mask=np.arange(len(x))[None,:]==idx[:,None];opt.zero_grad(set_to_none=True)
            primary,auxiliary=net(tx[idx],tx,tl,torch.from_numpy(mask),return_aux=True)
            main_loss,auxiliary_loss=g.physical_losses(primary,auxiliary,truth[idx],origin[idx],center,scale,float(y[:,1].mean()))
            loss=main_loss+auxiliary_loss
            if start==0:
                shared=[p for n,p in net.named_parameters() if n.split('.')[0] in ('encoder','key','label','transfer')]
                gm=torch.autograd.grad(main_loss,shared,retain_graph=True,allow_unused=True)
                ga=torch.autograd.grad(auxiliary_loss,shared,retain_graph=True,allow_unused=True)
                gm=torch.cat([(torch.zeros_like(p) if v is None else v).detach().flatten() for p,v in zip(shared,gm)])
                ga=torch.cat([(torch.zeros_like(p) if v is None else v).detach().flatten() for p,v in zip(shared,ga)])
                nm=float(gm.norm());na=float(ga.norm());den=nm*na
                gradient_route.append(dict(epoch=epoch+1,primary_shared_L2=nm,companion_shared_L2=na,cosine=None if den==0 else float(torch.dot(gm,ga))/den,primary_physical_loss=float(main_loss.detach()),companion_physical_loss=float(auxiliary_loss.detach()),detached=c['arm']=='detached_companion'))
                auxiliary_gradient_probe_vjps+=2
                if auxiliary_gradient_probe_vjps>360:raise ValueError('Perfit extra diagnostic VJP cap')
            if not torch.isfinite(loss):raise FloatingPointError('Loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):raise FloatingPointError('Nonfinite gradient')
            for branch in branch_gradient_max:
                branch_gradient_max[branch]=max(branch_gradient_max[branch],sum(float(p.grad.detach().abs().sum()) for p in getattr(net,branch).parameters() if p.grad is not None))
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),5.);max_grad=max(max_grad,float(grad));opt.step();updates+=1
            if updates>180*32:raise ValueError('Perfit optimizer cap')
    terminal=copy.deepcopy(model);terminal.net.eval()
    if selection_y is not None:net.load_state_dict(state);model.epoch=chosen
    else:chosen=budget
    nonzero=sum(float((v.detach()-terminal.net.state_dict()[k]).abs().sum()) for k,v in model.net.state_dict().items())
    terminal_motion={branch:sum(float((v-initial_state[k]).abs().sum()) for k,v in terminal.net.state_dict().items() if k.split('.')[0]==branch) for branch in branch_gradient_max}
    return dict(model=model,terminal_model=terminal,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent,np.eye(len(x),dtype=bool)),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=dict(fit_rows=len(x),prep_fingerprint=prep.fingerprint(),initial_parameter_sha256=initial,terminal_parameter_sha256=digest(terminal.net),selected_parameter_sha256=digest(model.net),optimizer_updates=updates,permutation_hashes=orders,max_unclipped_grad_norm=max_grad,branch_gradient_max=branch_gradient_max,terminal_branch_parameter_motion=terminal_motion,actual_passes=len(curves)-1,cap_exhausted=len(curves)-1==budget,convergence_proved=False,fit_normalizer_supervised_global_not_LOO=True,fit_center=center,fit_scale=scale,memory_rows=len(memory),support_parent_used=False,query_labels_in_gradient=False,graph_sha256=GRAPH_SHA,selected_terminal_parameter_distance=nonzero,gradient_route_first_minibatch=gradient_route,extra_gradient_probe_vjps=auxiliary_gradient_probe_vjps,auxiliary_shared_gradient=c['arm']=='shared_companion',auxiliary_loss_weight=1.,auxiliary_target='ownfit raw physical Time',auxiliary_served=False))
