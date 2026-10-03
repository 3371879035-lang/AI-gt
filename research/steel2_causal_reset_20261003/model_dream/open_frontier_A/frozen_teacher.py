"""Replace only13 exported neural components after value/Jacobian teaching.

Other W07 contribution remains outside through supplied parent. No claim of
complete19 teacher compression. Actual teacher loading occurs only in fit.
"""
import ctypes,os
def available_gib():
    if os.name!='nt':
        with open('/proc/meminfo') as f:return next(float(v.split()[1])/1048576 for v in f if v.startswith('MemAvailable:'))
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM')
    return s.avail/2**30
if available_gib()<5.9:raise MemoryError('RAM preimport below5.9GiB; skip without waiting')
import copy,hashlib,json,pathlib,types
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
NATIVE_LIMIT=threadpool_limits(limits=1);torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass
DEFAULTS=dict(arm='sobolev',width=256,layers=3,pretrain_epochs=80,max_epochs=180,
              patience=25,batch_size=128,lr=.001,weight_decay=.001,gradient_weight=.1,value_anchor=.1)
def guard(callback=None):
    if available_gib()<5:raise MemoryError('5GiB reserve')
    if callback:callback()
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

class Teacher(nn.Module):
    def __init__(self,states,names):
        super().__init__();self.states=states;self.names=list(names);self.experts=nn.ModuleList();self.columns=[];self.centers=[];self.scales=[]
        for item in states:
            guard();raw=item['source_bytes'];assert hashlib.sha256(raw).hexdigest()==item['source_sha256']
            scope=types.ModuleType('_frozen_sobolev_component');exec(compile(raw.decode('utf-8-sig'),'<frozen_teacher_source>','exec'),scope.__dict__)
            checkpoint=item['checkpoint'];recipe=scope.validate_recipe(checkpoint['recipe']);cols=[self.names.index(v) for v in recipe['input_features']]
            net=scope._model(len(cols),np.ones((2,2)),[1],recipe,checkpoint['seed']);net.load_state_dict(checkpoint['state_dict']);net.eval()
            for parameter in net.parameters():parameter.requires_grad_(False)
            self.experts.append(net);self.columns.append(cols)
            self.centers.append(torch.tensor(checkpoint['center'],dtype=torch.float64));self.scales.append(torch.tensor(checkpoint['scale'],dtype=torch.float64))
    def forward(self,x):
        result=torch.zeros(len(x),dtype=torch.float64,device=x.device)
        for item,net,cols,center,scale in zip(self.states,self.experts,self.columns,self.centers,self.scales):
            dtype=next(net.parameters()).dtype;out=net(((x[:,cols].double()-center)/scale).to(dtype))
            if out.ndim==3:out=out[:,:,1]
            if out.shape!=(len(x),1):raise ValueError('Time-only frozen output')
            result=result+float(item['coefficient'])*out[:,0].double()
        return result
    @classmethod
    def from_entries(cls,config,names):
        entries=config['warm_entries'];fit=config['fit_idx'];query=config['query_idx']
        if len(entries)!=13 or len(set(fit))!=len(fit) or set(fit)&set(query):raise ValueError('Exact13 lawful stage required')
        states=[]
        for entry in entries:
            guard()
            for path,digest in [('checkpoint_path','checkpoint_sha256'),('metadata_path','metadata_sha256'),('source_path','source_sha256')]:
                if sha(entry[path])!=entry[digest]:raise ValueError('Warm teacher source/hash drift')
            meta=json.loads(pathlib.Path(entry['metadata_path']).read_text('utf-8'))
            if meta['fit_idx']!=fit or meta.get('evaluation_labels_used') is not False:raise ValueError('Teacher fit/query legality')
            checkpoint=torch.load(entry['checkpoint_path'],map_location='cpu',weights_only=True)
            if checkpoint.get('cols',[1])!=[1]:raise ValueError('Time-only teacher')
            states.append(dict(source_bytes=pathlib.Path(entry['source_path']).read_bytes(),source_sha256=entry['source_sha256'],
                checkpoint=checkpoint,coefficient=float(entry['coefficient']),checkpoint_sha256=entry['checkpoint_sha256'],fit_idx_hash=hashlib.sha256(np.asarray(fit,dtype='<i8').tobytes()).hexdigest()))
        if abs(sum(v['coefficient'] for v in states)-.4276785714285714)>1e-12:raise ValueError('Wrong component mass')
        return cls(states,names)

class Prep:
    def __init__(self,x,names):
        self.names=list(names);self.cat=names.index('spout_no') if 'spout_no' in names else None
        self.numeric=[i for i in range(len(names)) if i!=self.cat];raw=np.asarray(x,float)[:,self.numeric]
        self.center=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in raw.T])
        filled=np.where(np.isfinite(raw),raw,self.center);self.scale=np.maximum(filled.std(0),1e-6)
        self.categories=[] if self.cat is None else sorted(set(np.asarray(x)[np.isfinite(np.asarray(x)[:,self.cat]),self.cat].tolist()))
        self.output_dim=len(self.numeric)+(len(self.categories)+1 if self.cat is not None else 0)
    def transform(self,x):
        center=x.new_tensor(self.center);scale=x.new_tensor(self.scale);raw=x[:,self.numeric]
        z=(torch.where(torch.isfinite(raw),raw,center)-center)/scale
        # Differentiable smooth tail compression, original amplitude retained.
        z=z/torch.sqrt(1+(z/3).square())
        if self.cat is not None:
            v=x[:,self.cat].detach();known=[(v==a).to(x.dtype) for a in self.categories]
            category=torch.stack(known+[1-torch.stack(known,1).sum(1) if known else torch.ones_like(v)],1)
            z=torch.cat([z,category],1)
        return z

