"""FIT-only resumable feature geometry; literal values, external selection."""
import copy,hashlib,os,pickle
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common import metric
from model import Net,Preprocessor,DTYPE,TEMPERATURE,literal_kernel,rnc_loss,id_allowed_mask,kernel_diagnostics,state_hash

SCHEMA='rank_geometry_literal_value_cpu_v1'
RUNG_POINTS=[0,80,160,320,640,1280,2560,4096,6144,8192,10240,12288,14336,16384,20480,24576,28672,32768]
def tree_hash(value):
    h=hashlib.sha256()
    def add(x):
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous().numpy();h.update(b'T'+str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes())
        elif isinstance(x,np.ndarray):h.update(b'N'+str(x.dtype).encode()+repr(x.shape).encode()+x.tobytes())
        elif isinstance(x,dict):
            h.update(b'D')
            for k in sorted(x,key=lambda z:(type(z).__name__,repr(z))):add(k);add(x[k])
        elif isinstance(x,(list,tuple)):
            h.update(b'L' if isinstance(x,list) else b'U')
            for q in x:add(q)
        else:h.update(type(x).__name__.encode()+repr(x).encode()+b';')
    add(value);return h.hexdigest()
def atomic_pickle(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial')
    t.write_bytes(pickle.dumps(value,protocol=5));os.replace(t,p)

class Model:
    def __init__(self,config):self.config=dict(config)
    def bind_ids(self,fit_ids,query_ids):
        a,b=np.asarray(fit_ids),np.asarray(query_ids)
        if a.ndim!=1 or b.ndim!=1 or len(np.unique(a))!=len(a) or len(np.unique(b))!=len(b) or set(a)&set(b):raise ValueError('Real unique disjoint roles')
        self.fit_ids=a.copy();self.query_ids=b.copy();return self
    def initialize(self,x,y,seed):
        c=self.config;x,y=np.asarray(x,float),np.asarray(y,float)
        if c['origin'] not in ('time','absolute_time','dual') or c['risk'] not in ('literal_mae','rnc'):raise ValueError('Declared finite origin/risk')
        if c['temperature']!=TEMPERATURE or c['lr']!=.001 or c['weight_decay']!=.0001:raise ValueError('Frozen geometry/optimizer')
        if not hasattr(self,'fit_ids') or len(x)!=len(self.fit_ids) or x.shape!=(len(y),24) or y.shape!=(len(x),2) or len(x)<6 or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Official positive FIT targets and IDs')
        if c['origin']=='time' and (not np.isfinite(x[:,23]).all() or (x[:,23]<=0).any()):raise ValueError('Lawful ownFIT OOF offset')
        torch.manual_seed(seed);self.seed=int(seed);self.pre=Preprocessor().fit(x);self.unit=y.mean(0)
        order=np.argsort(self.fit_ids,kind='stable');self.memory_ids=self.fit_ids[order];self.memory_x=x[order].copy();self.memory_y=y[order].copy()
        if c['origin']=='time':target=(self.memory_y[:,1:2]-self.memory_x[:,23:24])/self.unit[1]
        elif c['origin']=='absolute_time':target=self.memory_y[:,1:2]/self.unit[1]
        else:target=self.memory_y/self.unit
        self.memory_target=torch.tensor(target,dtype=DTYPE);self.memory_z,self.memory_cat=self.pre.transform(self.memory_x)
        self.net=Net(len(self.pre.categories),target.shape[1]);self.rng=np.random.default_rng(seed+91)
        self.initial_parameter_sha256=state_hash(self.net.state_dict());self.curves=[];self.events=[];self.completed_steps=0
        self.key_cache=None;self.key_cache_parameter_sha256=None;return self
    def refresh_keys(self):
        current=state_hash(self.net.state_dict())
        if self.key_cache is None or self.key_cache_parameter_sha256!=current:
            self.net.eval()
            with torch.no_grad():self.key_cache=torch.cat([self.net.encode(self.memory_z[i:i+128],self.memory_cat[i:i+128]) for i in range(0,len(self.memory_ids),128)]).detach()
            self.key_cache_parameter_sha256=current
        return self.key_cache
    def decode(self,x,values):
        a=np.asarray(x,float);v=np.asarray(values,float);origin=self.config['origin']
        if origin=='dual':p=v*self.unit
        else:
            if not np.isfinite(a[:,22]).all() or (a[:,22]<=0).any():raise ValueError('Frozen oldIron required at decode only')
            t=v[:,0]*self.unit[1]
            if origin=='time':
                if not np.isfinite(a[:,23]).all() or (a[:,23]<=0).any():raise ValueError('Legal sameFIT query Time offset')
                t=t+a[:,23]
            p=np.column_stack([a[:,22],t])
        return np.maximum(p,1e-6)
    def predict_values(self,x,query_ids,whole_chunk_exclusion=False):
        a=np.asarray(x,float);ids=np.asarray(query_ids)
        if len(a)!=len(ids) or len(np.unique(ids))!=len(ids):raise ValueError('Actual query features/IDs')
        z,cat=self.pre.transform(a);support=self.refresh_keys();outputs=[];diags=[]
        chunk=min(64,max(1,len(self.memory_ids)//3)) if whole_chunk_exclusion else 64
        for i in range(0,len(a),chunk):
            qids=ids[i:i+chunk];mask=id_allowed_mask(qids,self.memory_ids,qids if whole_chunk_exclusion else None)
            with torch.no_grad():
                qkeys=self.net.encode(z[i:i+chunk],cat[i:i+chunk]);pred,w=literal_kernel(qkeys,support,self.memory_target,mask=mask)
            outputs.append(pred.detach().numpy());diags.append(kernel_diagnostics(w,support,mask))
        return np.concatenate(outputs),diags
    def predict(self,x,query_ids=None):
        ids=self.query_ids if query_ids is None else np.asarray(query_ids)
        if len(x)!=len(ids) or set(ids)&set(self.memory_ids):raise ValueError('Heldout query absent from all FIT memory')
        v,_=self.predict_values(x,ids,False);return self.decode(x,v)
    def episode(self,q,s):
        if set(self.memory_ids[q])&set(self.memory_ids[s]):raise ValueError('FIT query/support roles overlap')
        indices=np.r_[q,s];keys=self.net.encode(self.memory_z[indices],self.memory_cat[indices]);qk,sk=keys[:len(q)],keys[len(q):]
        mask=id_allowed_mask(self.memory_ids[q],self.memory_ids[s],self.memory_ids[q])
        value,weights=literal_kernel(qk,sk,self.memory_target[s],mask=mask)
        mae=(value-self.memory_target[q]).abs().mean();rank=rnc_loss(keys,self.memory_target[indices])
        loss=mae if self.config['risk']=='literal_mae' else rank
        return loss,mae,rank,kernel_diagnostics(weights,sk,mask)
    def record(self,step):
        v,diags=self.predict_values(self.memory_x,self.memory_ids,True);p=self.decode(self.memory_x,v)
        q=np.arange(min(self.config['query_batch'],len(self.memory_ids)//3));s=np.arange(len(q),min(len(self.memory_ids),len(q)+self.config['context_size']))
        with torch.no_grad():loss,mae,rank,diag=self.episode(q,s)
        row=dict(step=int(step),training=metric(self.memory_y,p),FIT_episode_risk=float(loss),FIT_episode_MAE=float(mae),FIT_episode_RNC=float(rank),
            risk=self.config['risk'],origin=self.config['origin'],actual_parameter_sha256=state_hash(self.net.state_dict()),preprocessing_sha256=self.pre.digest(),
            FIT_diagnostic_excludes_whole_query_chunk=True,query_labels_in_model_or_optimizer=False,
            FIT_metrics_are_training_diagnostics_not_independent_validation=True,feature_keys_label_free=True,
            literal_support_values=True,context_size_training=self.config['context_size'],context_size_inference=len(self.memory_ids),
            support_scale_difference_disclosed=True,floor_fraction=float(np.mean(p<=1e-6)),
            wholeFIT_key_RMS=float(self.key_cache.double().square().mean().sqrt()),wholeFIT_key_SD=float(self.key_cache.double().std(0,unbiased=False).mean()),
            inference_context_entropy=float(np.mean([d['context_entropy'] for d in diags])),inference_effective_support=float(np.mean([d['effective_support'] for d in diags])),**diag)
        self.curves.append(row);return row
    def advance(self,x,y,target_steps,selection=None,fixed=True,seed=20261003,checkpoint_path=None,parent_checkpoint=None,identity=None,progress=None):
        if selection is not None or not fixed:raise ValueError('Selection truth is external; fixed path only')
        target_steps=int(target_steps);c=dict(self.config)
        if not 0<=target_steps<=c['max_steps']:raise ValueError('Source frozen budget')
        if parent_checkpoint:
            packet=pickle.loads(Path(parent_checkpoint).read_bytes())
            if packet['schema']!=SCHEMA or packet['identity']!=identity:raise ValueError('Actual source/data/seed resume identity')
            m=packet['model'];order=np.argsort(self.fit_ids,kind='stable')
            if m.config!=c or m.seed!=seed or not np.array_equal(m.fit_ids,self.fit_ids) or not np.array_equal(m.query_ids,self.query_ids):raise ValueError('Resume graph/seed/roles')
            if not np.array_equal(m.memory_x,np.asarray(x)[order],equal_nan=True) or not np.array_equal(m.memory_y,np.asarray(y)[order]):raise ValueError('Resume actual FIT changed')
            if state_hash(m.net.state_dict())!=packet['parameter_sha256'] or tree_hash(packet['optimizer'])!=packet['optimizer_tree_sha256'] or tree_hash((packet['numpy_rng'],packet['torch_rng']))!=packet['rng_tree_sha256']:raise ValueError('Resume state changed')
            self.__dict__=m.__dict__;self.rng.bit_generator.state=packet['numpy_rng'];torch.set_rng_state(packet['torch_rng'])
            optimizer=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);optimizer.load_state_dict(packet['optimizer'])
        else:
            self.initialize(x,y,seed);self.record(0);optimizer=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        if target_steps<self.completed_steps:raise ValueError('Resume latest only, no rewind')
        points=set(c['checkpoints'])|{target_steps}
        def checkpoint():
            self.net.eval()
            if checkpoint_path:
                opt=copy.deepcopy(optimizer.state_dict());nr=copy.deepcopy(self.rng.bit_generator.state);tr=torch.get_rng_state().clone()
                atomic_pickle(checkpoint_path,dict(schema=SCHEMA,identity=identity,model=self,optimizer=opt,numpy_rng=nr,torch_rng=tr,
                    completed_steps=self.completed_steps,parameter_sha256=state_hash(self.net.state_dict()),preprocessing_sha256=self.pre.digest(),
                    optimizer_tree_sha256=tree_hash(opt),rng_tree_sha256=tree_hash((nr,tr))))
            if progress:progress(self)
        if target_steps==self.completed_steps:checkpoint()
        for step in range(self.completed_steps+1,target_steps+1):
            order=self.rng.permutation(len(self.memory_ids));nq=min(c['query_batch'],len(order)//3);q,s=order[:nq],order[nq:nq+c['context_size']]
            self.net.train();optimizer.zero_grad(set_to_none=True);loss,mae,rank,diag=self.episode(q,s)
            if not torch.isfinite(loss):raise ValueError('Finite FIT objective')
            loss.backward()
            grads=[p.grad.flatten() for p in self.net.parameters() if p.grad is not None]
            if not grads or any(not torch.isfinite(g).all() for g in grads):raise ValueError('Actual finite geometry gradients')
            self.events.append(dict(step=step,FIT_only=True,risk=c['risk'],origin=c['origin'],FIT_risk=float(loss.detach()),FIT_kernel_MAE=float(mae.detach()),FIT_RNC=float(rank.detach()),
                gradient_norm=float(torch.cat(grads).norm()),query_rows=len(q),support_rows=len(s),same_single_feature_encode_rows=len(q)+len(s),
                support_query_IDs_disjoint=True,query_ID_sha256=hashlib.sha256(self.memory_ids[q].tobytes()).hexdigest(),support_ID_sha256=hashlib.sha256(self.memory_ids[s].tobytes()).hexdigest(),**diag))
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);optimizer.step();self.completed_steps=step;self.key_cache=None;self.key_cache_parameter_sha256=None
            if step in points:self.record(step);checkpoint()
        return dict(completed_steps=self.completed_steps,curves=self.curves,stage_events=self.events)
    def fit(self,x,y,selection=None,fixed=None,seed=20261003):
        if fixed is None or selection is not None:raise ValueError('Fixed external completed budget required')
        return self.advance(x,y,int(fixed),fixed=True,seed=seed)

def create(config):return Model(config)
def configs():
    return [dict(id='G_'+risk+'_'+origin,method='rank_geometry_literal_values',origin=origin,risk=risk,policy_group=risk,
        label_space={'time':'residual_time','absolute_time':'absolute_time','dual':'absolute_dual'}[origin],
        max_steps=32768,checkpoints=RUNG_POINTS,lr=.001,weight_decay=.0001,temperature=2.,query_batch=32,context_size=96,
        initial_support_grace_steps=8192,feature_only_encoder=True,literal_values=True,one_view_RNC=True,fixed_learning_rate=True)
        for risk in ('literal_mae','rnc') for origin in ('time','absolute_time','dual')]
