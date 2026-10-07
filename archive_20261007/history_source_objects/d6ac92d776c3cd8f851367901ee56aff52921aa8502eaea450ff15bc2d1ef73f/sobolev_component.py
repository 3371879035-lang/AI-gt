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

class Student(nn.Module):
    def __init__(self,d,c):
        super().__init__();layers=[];previous=d
        for _ in range(c['layers']):layers.extend([nn.Linear(previous,c['width']),nn.GELU()]);previous=c['width']
        self.body=nn.Sequential(*layers);self.head=nn.Linear(previous,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):return nn.functional.softplus(self.head(self.body(x))[:,0]+float(np.log(np.expm1(1.))))+1e-6

class Model:
    def __init__(self,prep,student,teacher,c,scale):self.prep=prep;self.student=student;self.teacher=teacher;self.c=c;self.scale=float(scale)
    def component(self,raw):return self.scale*self.student(self.prep.transform(raw.to(next(self.student.parameters()).dtype)))
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Matching parent required')
        self.student.eval();self.teacher.eval()
        with torch.no_grad():
            for start in range(0,len(x),128):
                guard();raw=torch.tensor(np.asarray(x)[start:start+128],dtype=torch.float64)
                p[start:start+128,1]=np.maximum(p[start:start+128,1]+(self.component(raw).double()-self.teacher(raw)).numpy(),1e-6)
        return p
    def save(self,path):torch.save(dict(prep=self.prep.__dict__,student=self.student.state_dict(),teacher_states=self.teacher.states,c=self.c,scale=self.scale),path)
    @classmethod
    def load(cls,path):
        guard();v=torch.load(path,map_location='cpu',weights_only=False);prep=Prep.__new__(Prep);prep.__dict__.update(v['prep'])
        student=Student(prep.output_dim,v['c']);student.load_state_dict(v['student']);teacher=Teacher(v['teacher_states'],prep.names)
        return cls(prep,student,teacher,v['c'],v['scale'])

def targets(teacher,raw,prep,callback):
    values=[];gradients=[]
    for start in range(0,len(raw),32):
        guard(callback);q=raw[start:start+32].detach().clone().requires_grad_(True);value=teacher(q)
        gradient=torch.autograd.grad(value.sum(),q)[0][:,prep.numeric]*q.new_tensor(prep.scale)
        values.append(value.detach());gradients.append(gradient.detach())
    return torch.cat(values),torch.cat(gradients)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR fixed settings')
    guard(callback);c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
    if c['arm'] not in ('value_only','sobolev'):raise ValueError('Unknown arm')
    if selected_settings is not None:
        if any(c[k]!=selected_settings[k] for k in DEFAULTS) or not 0<=selected_settings['epochs']<=c['max_epochs']:raise ValueError('Fixed recipe mismatch')
    x=np.asarray(x,float);y=np.asarray(y,float);parent=np.asarray(parent,float)
    if y.shape!=(len(x),2) or parent.shape!=y.shape or not np.isfinite(y).all() or (y<=0).any() or len(x)<16:raise ValueError('Fit scope')
    if len(config['fit_idx'])!=len(x) or len(config['query_idx'])!=len(query_x):raise ValueError('Stage row-count binding')
    if selection_y is not None and (np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (np.asarray(selection_y)<=0).any()):raise ValueError('Inner labels')
    teacher=Teacher.from_entries(config,list(names));prep=Prep(x,list(names));raw=torch.tensor(x,dtype=torch.float64)
    value,teacher_gradient=targets(teacher,raw,prep,callback);scale=float(value.mean())
    if not scale>0 or not torch.isfinite(value).all() or not torch.isfinite(teacher_gradient).all():raise ValueError('Teacher component')
    torch.manual_seed(int(seed));rng=np.random.default_rng(int(seed));student=Student(prep.output_dim,c);model=Model(prep,student,teacher,c,scale)
    optimizer=torch.optim.AdamW(student.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);truth=torch.tensor(y[:,1],dtype=torch.float64);base=torch.tensor(parent[:,1],dtype=torch.float64)
    normalizer=float(y[:,1].mean());pretraining=[]
    def batch_loss(rows,supervised):
        q=raw[rows].detach().clone().requires_grad_(True);pred=model.component(q).double()
        value_loss=((pred-value[rows])/scale).square().mean();gradient_loss=pred.new_zeros(())
        if c['arm']=='sobolev':
            gradient=torch.autograd.grad(pred.sum(),q,create_graph=True)[0][:,prep.numeric]*q.new_tensor(prep.scale)
            gradient_loss=((gradient-teacher_gradient[rows])/scale).square().mean()
        loss=(c['value_anchor'] if supervised else 1.)*value_loss+c['gradient_weight']*gradient_loss
        if supervised:loss=loss+((base[rows]-value[rows]+pred).clamp_min(1e-6)-truth[rows]).abs().mean()/normalizer
        return loss,float(value_loss.detach()),float(gradient_loss.detach())
    for epoch in range(c['pretrain_epochs']):
        order=rng.permutation(len(x));vl=[];gl=[]
        for start in range(0,len(x),c['batch_size']):
            guard(callback);rows=order[start:start+c['batch_size']];optimizer.zero_grad();loss,v,g=batch_loss(rows,False);loss.backward();optimizer.step();vl.append(v);gl.append(g)
        pretraining.append(dict(pretrain_epoch=epoch+1,value_mse=float(np.mean(vl)),gradient_mse=float(np.mean(gl))))
    best=float('inf');chosen=0;state=copy.deepcopy(student.state_dict());stale=0;curves=[]
    budget=c['max_epochs'] if selection_y is not None else int(selected_settings['epochs'])
    for epoch in range(budget+1):
        guard(callback);row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()))
        if selection_y is not None:
            metric=float(np.abs(model.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
            if metric<best-1e-10:best=metric;chosen=epoch;state=copy.deepcopy(student.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if epoch==budget or (selection_y is not None and stale>=c['patience']):break
        order=rng.permutation(len(x))
        for start in range(0,len(x),c['batch_size']):
            guard(callback);optimizer.zero_grad();loss,_,_=batch_loss(order[start:start+c['batch_size']],True);loss.backward();optimizer.step()
    if selection_y is not None:student.load_state_dict(state)
    else:chosen=budget
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,
        diagnostics=dict(pretraining_curves=pretraining,teacher_members=13,teacher_coefficient_mass=.4276785714285714,teacher_is_in_fit_not_honest_OOF=True,
        not_complete19_distillation=True,teacher_input_derivatives_not_HEAD_JVP=True,epoch0_after_pretraining_not_exact_parent=True,fit_rows=len(x),query_labels_in_fit=False))
