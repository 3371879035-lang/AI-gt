"""VIME-inspired fit-only corruption identification origin; not full VIME.

Same encoder/reconstruction/mask/Time graph in both arms. Only corruption
labels aligned versus independently row-shuffled differ during pretraining.
No mask indicators, query rows, target labels or teacher in pretraining.
"""
import ctypes,os,copy,hashlib,numbers,pickle
def ram():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM')
    return s.avail/2**30
if ram()<5.9:raise MemoryError('preimport5.9GiB')
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)
DEFAULTS=dict(arm='aligned',pretrain_epochs=40,max_epochs=120,patience=25)
FLOOR=.001
def guard(callback=None):
    if ram()<5:raise MemoryError('runtime5GiB')
    if callback:callback()
def statehash(net):return hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
def validate(config,seed,settings):
    if set(config)-set(DEFAULTS):raise ValueError('unknown config')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('aligned','shuffled'):raise ValueError('arm')
    if isinstance(seed,bool) or not isinstance(seed,numbers.Integral) or not 0<=seed<2**63:raise ValueError('seed')
    for k,cap in [('pretrain_epochs',40),('max_epochs',120),('patience',25)]:
        if isinstance(c[k],bool) or not isinstance(c[k],numbers.Integral) or not 1<=c[k]<=cap:raise ValueError(k)
    if settings is not None:
        if set(settings)!=set(DEFAULTS)|{'epochs'} or any(settings[k]!=c[k] for k in DEFAULTS):raise ValueError('settings')
        if isinstance(settings['epochs'],bool) or not isinstance(settings['epochs'],numbers.Integral) or not 0<=settings['epochs']<=c['max_epochs']:raise ValueError('epoch')
    return c
class Prep:
    def __init__(self,x,names):
        if len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:raise ValueError('22 fields')
        self.names=list(names);self.cat=names.index('spout_no');self.num=[j for j in range(22) if j!=self.cat]
        a=np.asarray(x,float);z=a[:,self.num];self.median=np.nan_to_num(np.nanmedian(np.where(np.isfinite(z),z,np.nan),0));z=np.where(np.isfinite(z),z,self.median);self.scale=np.maximum(z.std(0),1e-6);self.categories=sorted(set(a[np.isfinite(a[:,self.cat]),self.cat]));self.dim=21+len(self.categories)+1
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=22:raise ValueError('schema')
        z=a[:,self.num];z=np.where(np.isfinite(z),z,self.median);out=np.zeros((len(a),self.dim),np.float32);out[:,:21]=np.clip((z-self.median)/self.scale,-8,8);lookup={v:j for j,v in enumerate(self.categories)}
        for i,v in enumerate(a[:,self.cat]):out[i,21+lookup.get(v,len(self.categories))]=1
        return out
class Net(nn.Module):
    def __init__(self,dim):
        super().__init__();self.encoder=nn.Sequential(nn.Linear(dim,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU());self.mask=nn.Linear(48,22);self.decode=nn.Linear(48,dim);self.time=nn.Linear(48,1);nn.init.zeros_(self.time.weight);nn.init.zeros_(self.time.bias)
    def forward(self,x):return self.time(self.encoder(x)).squeeze(1)
def corrupt(z,rng):
    # Whole original fields, empirical within-fit column permutations; equality
    # corrects nominal/numeric collisions just as author's pretext_generator.
    n=len(z);flags=rng.random((n,22))<.3;out=z.copy();donors=np.empty((n,22),np.int64)
    for j in range(22):
        ids=rng.permutation(n);donors[:,j]=ids
        if j<21:out[:,j]=np.where(flags[:,j],z[ids,j],z[:,j])
        else:out[:,21:]=np.where(flags[:,j,None],z[ids,21:],z[:,21:])
    labels=np.column_stack([out[:,:21]!=z[:,:21],np.any(out[:,21:]!=z[:,21:],axis=1)]).astype(np.float32)
    return out,labels,donors
def shuffled_labels(labels,rng):
    return np.column_stack([labels[rng.permutation(len(labels)),j] for j in range(22)]).astype(np.float32)
def reconstruction(net,tx,truth,labels):
    hidden=net.encoder(tx);decoded=net.decode(hidden);logits=net.mask(hidden)
    feature=((decoded[:,:21]-truth[:,:21]).square().sum(1)+nn.functional.cross_entropy(decoded[:,21:],truth[:,21:].argmax(1),reduction='none')).mean()/22
    mask=nn.functional.binary_cross_entropy_with_logits(logits,labels)
    return mask+2*feature,mask,feature,logits
class Model:
    def __init__(self,net,prep,c,center,scale,fit_digest,pretrain_hash):self.net=net;self.prep=prep;self.c=c;self.center=center;self.scale=scale;self.fit_digest=fit_digest;self.pretrain_hash=pretrain_hash
    def raw_predict(self,x):
        self.net.eval()
        with torch.no_grad():return self.center+self.scale*self.net(torch.from_numpy(self.prep.transform(x))).double().numpy()
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float)
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('parent')
        out=p.copy();out[:,1]=np.maximum(self.raw_predict(x),FLOOR);return out
    def diagnostics(self,x):
        r=self.raw_predict(x);return dict(rows=len(x),clamp_fraction=float((r<FLOOR).mean()),raw_min=float(r.min()),raw_max=float(r.max()),parent_Time_used=False,query_pretraining=False,net_sha256=statehash(self.net))
    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),prep=self.prep.__dict__,c=self.c,center=self.center,scale=self.scale,fit_digest=self.fit_digest,pretrain_hash=self.pretrain_hash),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False);prep=Prep.__new__(Prep);prep.__dict__.update(v.pop('prep'));net=Net(prep.dim);net.load_state_dict(v.pop('state'));return cls(net=net,prep=prep,**v)
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('selection XOR ownrefit')
    c=validate(config,seed,selected_settings);x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<4 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('fit targets')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('inner targets')
    with threadpool_limits(limits=1),torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed));prep=Prep(x,names);z=prep.transform(x);tx=torch.from_numpy(z);net=Net(prep.dim);initial_hash=statehash(net);center=float(np.median(y[:,1]));scale=max(float(y[:,1].std()),1e-3);model=Model(net,prep,c,center,scale,hashlib.sha256(z.tobytes()).hexdigest(),'');pre=[];rng=np.random.default_rng(int(seed)+701);shuffle_rng=np.random.default_rng(int(seed)+702)
        params=list(net.encoder.parameters())+list(net.mask.parameters())+list(net.decode.parameters());opt=torch.optim.AdamW(params,lr=.001,weight_decay=.001)
        # Entire fit determines donors. Both arms consume identical random streams.
        for epoch in range(1,c['pretrain_epochs']+1):
            guard(callback);corrupted,actual,donors=corrupt(z,rng);fake=shuffled_labels(actual,shuffle_rng);labels=actual if c['arm']=='aligned' else fake;order=rng.permutation(len(z));losses=[];gn=[]
            for start in range(0,len(z),128):
                ids=order[start:start+128];opt.zero_grad(set_to_none=True);loss,mask,feature,_=reconstruction(net,torch.from_numpy(corrupted[ids]),tx[ids],torch.from_numpy(labels[ids]));loss.backward();gn.append(float(nn.utils.clip_grad_norm_(params,5.)));opt.step();losses.append([float(loss.detach()),float(mask.detach()),float(feature.detach())])
            with torch.no_grad():
                _,m,f,l=reconstruction(net,torch.from_numpy(corrupted),tx,torch.from_numpy(labels));acc=float(((l>0)==torch.from_numpy(actual).bool()).float().mean())
            pre.append(dict(epoch=epoch,objective=float(m+2*f),mask_BCE=float(m),reconstruction=float(f),actual_mask_detection_accuracy=acc,actual_mask_prevalence=actual.mean(0).tolist(),supervision_mask_prevalence=labels.mean(0).tolist(),mask_alignment_fraction=float((actual==labels).mean()),encoder_gradient_norm_max=max(gn),corrupted_sha256=hashlib.sha256(corrupted.tobytes()).hexdigest(),labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),donors_within_fit=True,query_rows_used=0,targets_used=False))
        model.pretrain_hash=statehash(net);pretrained_encoder={k:v.clone() for k,v in net.encoder.state_dict().items()};opt=torch.optim.AdamW(list(net.encoder.parameters())+list(net.time.parameters()),lr=.001,weight_decay=.001);rng=np.random.default_rng(int(seed)+703);truth=torch.from_numpy(y[:,1].astype(np.float32));curves=[];best=float('inf');snapshot=None;selected=0;stale=0
        def record(epoch):
            nonlocal best,snapshot,selected,stale
            fit=model.predict(x,parent);row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(fit[:,1]-y[:,1]).mean()),diagnostics=model.diagnostics(x))
            if selection_y is not None:
                value=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=value
                if value<best-1e-9:best=value;selected=epoch;snapshot=copy.deepcopy(net.state_dict());stale=0
                else:stale+=1
            curves.append(row)
        record(0);budget=c['max_epochs'] if selected_settings is None else selected_settings['epochs']
        for epoch in range(1,budget+1):
            guard(callback);order=rng.permutation(len(z))
            for start in range(0,len(z),128):
                ids=order[start:start+128];opt.zero_grad(set_to_none=True);served=torch.clamp(center+scale*net(tx[ids]),min=FLOOR);loss=(served-truth[ids]).abs().mean();loss.backward();nn.utils.clip_grad_norm_(list(net.encoder.parameters())+list(net.time.parameters()),5.);opt.step()
            record(epoch)
            if selection_y is not None and stale>=c['patience']:break
        if snapshot is not None:net.load_state_dict(snapshot)
        else:selected=budget
        return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':selected},curves=curves,pretraining_curves=pre,initial_hash=initial_hash,pretrain_hash=model.pretrain_hash,diagnostics=model.diagnostics(query_x),fit_state=dict(prep=prep.__dict__,center_min=center,scale_min=scale,fit_digest=model.fit_digest),pretrained_encoder=pretrained_encoder)
