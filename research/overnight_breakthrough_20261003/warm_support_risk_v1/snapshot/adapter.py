"""Explicit RNC->literal-MAE state transition, paired support-role risk.

Only one source-bound transition is permitted. It preserves real AdamW/RNG and
all FIT state; every subsequent resume requires the new exact identity/config.
No query labels, external metric, model initialization or optimizer reset.
"""
from pathlib import Path
import copy,hashlib,io,json,os,pickle,time
import numpy as np
import torch
from torch import nn
from model import Net,Preprocessor,DTYPE,TEMPERATURE,literal_kernel,id_allowed_mask,kernel_diagnostics,state_hash

SCHEMA='warm_RNC_literal_MAE_support_role_cpu_v1'
PARENT_SCHEMA='rank_geometry_literal_value_cpu_v1'
PARENT_MODEL_SHA='1eeb8f7d7d6b6eaa179af0ca5321238c22f70c4428194f109d8534777d0b2e35'
PARENT_ADAPTER_SHA='c0abb2804748760db3530bbd0bada022b9a09edd3bd85f01f4ee52f6398e4706'
RUNG_POINTS=[0,64,256,1024,2048,4096,8192,12288,16384,20480,24576,28672,32768]

def need(condition,message):
    if not condition:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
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
def metric(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))
def optimizer_steps(optimizer_state):
    values=[int(v['step'].item()) if isinstance(v['step'],torch.Tensor) else int(v['step'])
            for v in optimizer_state['state'].values() if 'step' in v]
    need(values,'Actual initialized AdamW moments required')
    return dict(min=min(values),max=max(values),initialized_parameters=len(values))

class _ParentState:
    """Trusted old checkpoint attributes, never old initializer/train methods."""
    pass
class _ParentUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module=='adapter' and name=='Model':return _ParentState
        return super().find_class(module,name)
def load_parent_packet(path):
    # Only callers' exact-hash trusted local files. Not an upload parser.
    return _ParentUnpickler(io.BytesIO(Path(path).read_bytes())).load()

class WarmModel:
    def __init__(self,config):
        self.config=dict(config)
        c=self.config
        need(c['origin']=='absolute_time' and c['risk']=='literal_mae' and c['label_space']=='absolute_time','Only declared raw-Time MAE risk')
        need(c['support_role'] in ('sampled96','all_fit_minus_Q32'),'Exactly two support-role arms')
        need(c['temperature']==2. and c['lr']==.001 and c['weight_decay']==.0001 and c['clip_norm']==2.,'Frozen inherited optimization')
        need(c['query_batch']==32 and c['context_size']==96 and 0<=c['max_steps']<=32768,'Frozen query/support constants')
    def bind_ids(self,fit_ids,query_ids):
        f,q=np.asarray(fit_ids),np.asarray(query_ids)
        need(f.ndim==q.ndim==1 and len(np.unique(f))==len(f) and len(np.unique(q))==len(q) and not(set(f)&set(q)),'Actual unique disjoint FIT/query roles')
        self.fit_ids=f.copy();self.query_ids=q.copy();return self
    def _check_data(self,x,y):
        x,y=np.asarray(x,float),np.asarray(y,float)
        need(x.shape==(len(self.fit_ids),24) and y.shape==(len(self.fit_ids),2) and len(x)>=128,'Actual FIT packet shapes and96+32 rows')
        need(np.isfinite(x[:,:22]).all() and np.isnan(x[:,23]).all() and np.isfinite(x[:,22]).all() and (x[:,22]>0).all(),'Physical raw22/oldIron; parentTime must be absent')
        need(np.isfinite(y).all() and (y>0).all(),'Official positive FIT labels')
        order=np.argsort(self.fit_ids,kind='stable')
        need(np.array_equal(self.memory_ids,self.fit_ids[order]) and np.array_equal(self.memory_x,x[order],equal_nan=True) and np.array_equal(self.memory_y,y[order]),'Exact original FIT data/role preservation')
        need(not set(self.memory_ids)&set(self.query_ids),'Query absent from all lawful FIT memory')
    def _optimizer(self,state):
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.0001)
        optimizer.load_state_dict(copy.deepcopy(state))
        need(tree_hash(optimizer.state_dict())==tree_hash(state),'Exact complete AdamW state/group restoration')
        need(all(g['lr']==.001 and g['weight_decay']==.0001 for g in optimizer.param_groups),'Actual inherited optimizer hyperparameters')
        return optimizer
    def initialize_from_packet(self,x,y,warm_parent,identity,seed):
        need(not hasattr(self,'net'),'Only one explicit risk transition per new model')
        p=dict(warm_parent);source_result=Path(p['source_result']);snapshot=Path(p['source_snapshot'])
        need(sha(source_result)==p['source_RESULT_sha256'],'Exact RNC source RESULT')
        r=json.loads(source_result.read_text(encoding='utf-8'))
        sources=p['sources'];need(r['sources']==sources,'Exact parent source dictionary')
        need(sources['model.py']==PARENT_MODEL_SHA and sources['adapter.py']==PARENT_ADAPTER_SHA,'Canonical parent architecture/protocol')
        for name,h in sources.items():need(sha(snapshot/name)==h,'Unchanged frozen parent source '+name)
        need(sha(p['checkpoint'])==p['checkpoint_sha256']==r['checkpoint_sha256'],'Actual RNC checkpoint byte hash')
        need(sha(p['model'])==p['model_sha256']==r['model_sha256'],'Actual RNC saved model byte hash')
        need(p['data_sha256']==r['data_sha256'],'Actual lawful parent data binding')
        need(r['config']['origin']=='absolute_time' and r['config']['risk']=='rnc' and r['config']['label_space']=='absolute_time','Known RNC raw-Time representation start')
        need(r['completed_steps']==p['base_step'] and seed==r['seed'],'Actual selected RNC point/seed')
        packet=load_parent_packet(p['checkpoint']);need(packet['schema']==PARENT_SCHEMA,'Original checkpoint state schema')
        m=packet['model'];need(type(m) is _ParentState,'Original adapter.Model mapped to trusted state only')
        need(m.config==r['config'] and m.seed==seed and m.completed_steps==p['base_step']==packet['completed_steps'],'Parent graph/counters')
        need(np.array_equal(m.fit_ids,self.fit_ids) and np.array_equal(m.query_ids,self.query_ids),'Parent exact same FIT/query IDs')
        need(state_hash(m.net.state_dict())==packet['parameter_sha256']==r['latest_parameter_sha256'],'Parent actual parameters')
        need(m.pre.digest()==packet['preprocessing_sha256']==r['preprocessing_sha256'],'Parent normalization')
        need(tree_hash(packet['optimizer'])==packet['optimizer_tree_sha256']==r['optimizer_tree_sha256'],'Parent complete AdamW moments/groups')
        need(tree_hash((packet['numpy_rng'],packet['torch_rng']))==packet['rng_tree_sha256']==r['rng_tree_sha256'],'Parent exact NumPy/Torch RNG')
        need(tree_hash(m.rng.bit_generator.state)==tree_hash(packet['numpy_rng']),'Parent actual sampler generator')
        steps=optimizer_steps(packet['optimizer']);need(steps['min']==steps['max']==p['base_step'],'Parent actual AdamW steps equal completedRNC steps')
        need(isinstance(m.net,Net) and isinstance(m.pre,Preprocessor),'Exact canonical model classes')
        for name in ('net','pre','unit','memory_ids','memory_x','memory_y','memory_target','memory_z','memory_cat','rng','key_cache','key_cache_parameter_sha256','initial_parameter_sha256'):
            setattr(self,name,copy.deepcopy(getattr(m,name)))
        self.seed=int(seed);self.base_RNC_step=int(p['base_step']);self.additional_MAE_steps=0;self.completed_steps=0
        self.curves=[];self.events=[];self.parent_reference=p;self.parent_config=copy.deepcopy(m.config)
        self.transition_identity=copy.deepcopy(identity)
        self._check_data(x,y)
        need(np.array_equal(self.unit,np.asarray(y,float).mean(0)) and torch.equal(self.memory_target,torch.tensor(self.memory_y[:,1:2]/self.unit[1],dtype=torch.float32)),'Frozen original FIT units/literal values')
        need(self.key_cache_parameter_sha256==packet['parameter_sha256'] and torch.isfinite(self.key_cache).all(),'Existing current FIT keycache')
        self.rng.bit_generator.state=copy.deepcopy(packet['numpy_rng']);torch.set_rng_state(packet['torch_rng'].clone())
        optimizer=self._optimizer(packet['optimizer'])
        self.transition_receipt=dict(explicit_RNC_to_literal_MAE_risk_transition=True,
            source_RESULT_sha256=p['source_RESULT_sha256'],checkpoint_sha256=p['checkpoint_sha256'],
            base_RNC_step=self.base_RNC_step,additional_MAE_steps=0,parameter_sha256=state_hash(self.net.state_dict()),
            preprocessing_sha256=self.pre.digest(),optimizer_tree_sha256=tree_hash(optimizer.state_dict()),
            rng_tree_sha256=tree_hash((self.rng.bit_generator.state,torch.get_rng_state())),
            parent_optimizer_tree_sha256=packet['optimizer_tree_sha256'],parent_rng_tree_sha256=packet['rng_tree_sha256'],
            exact_parent_parameters_preprocessor_optimizer_RNG_preserved=True,optimizer_reset=False,
            query_labels_read=False,source_data_roles_unchanged=True)
        need(self.transition_receipt['optimizer_tree_sha256']==packet['optimizer_tree_sha256']
             and self.transition_receipt['rng_tree_sha256']==packet['rng_tree_sha256'],'Transition preserves actual state bitexact')
        return optimizer
    def refresh_keys(self):
        current=state_hash(self.net.state_dict())
        if self.key_cache is None or self.key_cache_parameter_sha256!=current:
            self.net.eval()
            with torch.no_grad():self.key_cache=torch.cat([self.net.encode(self.memory_z[i:i+128],self.memory_cat[i:i+128]) for i in range(0,len(self.memory_ids),128)]).detach()
            self.key_cache_parameter_sha256=current
        return self.key_cache
    def decode(self,x,values):
        a,v=np.asarray(x,float),np.asarray(values,float)
        need(a.shape==(len(v),24) and np.isfinite(a[:,22]).all() and (a[:,22]>0).all(),'Exact frozen oldIron decode only')
        need(v.shape==(len(a),1),'Literal rawTime scalar output')
        return np.maximum(np.column_stack([a[:,22],v[:,0]*self.unit[1]]),1e-6)
    def predict_values(self,x,query_ids,whole_chunk_exclusion=False):
        a,ids=np.asarray(x,float),np.asarray(query_ids)
        need(len(a)==len(ids) and len(np.unique(ids))==len(ids),'Actual query feature/ID packet')
        z,cat=self.pre.transform(a);support=self.refresh_keys();outputs=[];diags=[]
        for i in range(0,len(a),64):
            qids=ids[i:i+64];mask=id_allowed_mask(qids,self.memory_ids,qids if whole_chunk_exclusion else None)
            with torch.no_grad():
                qkeys=self.net.encode(z[i:i+64],cat[i:i+64]);pred,w=literal_kernel(qkeys,support,self.memory_target,mask=mask)
            outputs.append(pred.detach().numpy());diags.append(kernel_diagnostics(w,support,mask))
        return np.concatenate(outputs),diags
    def predict(self,x,query_ids=None):
        ids=self.query_ids if query_ids is None else np.asarray(query_ids)
        need(not set(ids)&set(self.memory_ids),'Heldout query absent from whole FIT memory')
        v,_=self.predict_values(x,ids);return self.decode(x,v)
    def episode(self,q,s):
        need(len(q)==32 and len(s)>=96 and not(set(self.memory_ids[q])&set(self.memory_ids[s])),'Exactly32 disjoint actual query roles')
        expected=96 if self.config['support_role']=='sampled96' else len(self.memory_ids)-32
        need(len(s)==expected,'Exact declared support-role risk')
        indices=np.r_[q,s]
        # No detached cache: both query and every support key belong to the
        # current encoder graph. The original per-row feature model is reused.
        keys=self.net.encode(self.memory_z[indices],self.memory_cat[indices])
        qkeys,skeys=keys[:32],keys[32:]
        if torch.is_grad_enabled():qkeys.retain_grad();skeys.retain_grad()
        mask=id_allowed_mask(self.memory_ids[q],self.memory_ids[s],self.memory_ids[q])
        value,w=literal_kernel(qkeys,skeys,self.memory_target[s],mask=mask)
        loss=(value-self.memory_target[q]).abs().mean()
        return loss,value,kernel_diagnostics(w,skeys,mask),(qkeys,skeys)
    def record(self,step,optimizer):
        v,diags=self.predict_values(self.memory_x,self.memory_ids,True)
        q=np.arange(32);s=np.arange(32,128 if self.config['support_role']=='sampled96' else len(self.memory_ids))
        with torch.no_grad():loss,value,diag,_=self.episode(q,s)
        self.net.eval()
        row=dict(step=int(step),additional_MAE_steps=int(step),base_RNC_step=self.base_RNC_step,
            total_parameter_updates=self.base_RNC_step+int(step),training=metric(self.memory_y,self.decode(self.memory_x,v)),
            FIT_episode_MAE=float(loss),risk='literal_mae',support_role=self.config['support_role'],
            actual_parameter_sha256=state_hash(self.net.state_dict()),preprocessing_sha256=self.pre.digest(),
            optimizer_tree_sha256=tree_hash(optimizer.state_dict()),
            rng_tree_sha256=tree_hash((self.rng.bit_generator.state,torch.get_rng_state())),
            actual_AdamW_steps=optimizer_steps(optimizer.state_dict()),
            inference_effective_support=float(np.mean([d['effective_support'] for d in diags])),
            FIT_diagnostic_excludes_whole_query_chunk=True,context_size_training=len(s),
            context_size_inference=len(self.memory_ids),full_support_gradient_enabled=True,
            query_labels_in_model_or_optimizer=False,oldIron_from_frozen_legal_parent=True,
            point0_is_existing_RNC_geometry_not_new_gain=step==0,**diag)
        if step==0:row['transition_receipt']=copy.deepcopy(self.transition_receipt)
        self.curves.append(row);return row
    def advance(self,x,y,target_steps,selection=None,fixed=True,seed=20261003,
                checkpoint_path=None,parent_checkpoint=None,identity=None,warm_parent=None,progress=None):
        need(selection is None and fixed is True,'Own-inner/outer query truth is external only')
        need(identity is not None and warm_parent is not None,'Stable frozen source/data identities and lineage required')
        target_steps=int(target_steps);need(0<=target_steps<=self.config['max_steps'],'Finite additionalupdate bound')
        if parent_checkpoint:
            packet=pickle.loads(Path(parent_checkpoint).read_bytes())
            need(packet['schema']==SCHEMA and packet['identity']==identity,'Strict newsource/config/data resume identity')
            m=packet['model'];need(type(m) is WarmModel and m.config==self.config and m.seed==seed,'Strict newrisk model/config/seed')
            need(m.parent_reference==warm_parent and packet['base_RNC_step']==m.base_RNC_step,'Same explicit originalRNC lineage')
            need(np.array_equal(m.fit_ids,self.fit_ids) and np.array_equal(m.query_ids,self.query_ids),'Strict resume actual roles')
            need(state_hash(m.net.state_dict())==packet['parameter_sha256'] and m.pre.digest()==packet['preprocessing_sha256'],'Resume parameter/preprocessing binding')
            need(tree_hash(packet['optimizer'])==packet['optimizer_tree_sha256'] and tree_hash((packet['numpy_rng'],packet['torch_rng']))==packet['rng_tree_sha256'],'Resume complete AdamW/RNG binding')
            need(m.additional_MAE_steps==packet['additional_MAE_steps']==packet['completed_steps'],'Additionalupdate counters')
            need(m.transition_identity==identity and tree_hash(m.rng.bit_generator.state)==tree_hash(packet['numpy_rng']),'Resume stored identity/sampler state')
            steps=optimizer_steps(packet['optimizer'])
            need(steps['min']==steps['max']==m.base_RNC_step+m.additional_MAE_steps==packet['total_parameter_updates'],'Resume actual AdamW total update count')
            self.__dict__=m.__dict__;self._check_data(x,y)
            self.rng.bit_generator.state=copy.deepcopy(packet['numpy_rng']);torch.set_rng_state(packet['torch_rng'].clone())
            optimizer=self._optimizer(packet['optimizer'])
        else:
            optimizer=self.initialize_from_packet(x,y,warm_parent,identity,seed);self.record(0,optimizer)
        need(target_steps>=self.additional_MAE_steps,'Resume latest completed state only, no rewind')
        points=set(self.config['checkpoints'])|{target_steps}
        def checkpoint():
            self.net.eval();self.completed_steps=self.additional_MAE_steps
            if checkpoint_path:
                opt=copy.deepcopy(optimizer.state_dict());nr=copy.deepcopy(self.rng.bit_generator.state);tr=torch.get_rng_state().clone()
                atomic_pickle(checkpoint_path,dict(schema=SCHEMA,identity=copy.deepcopy(identity),model=self,
                    optimizer=opt,numpy_rng=nr,torch_rng=tr,completed_steps=self.additional_MAE_steps,
                    base_RNC_step=self.base_RNC_step,additional_MAE_steps=self.additional_MAE_steps,
                    total_parameter_updates=self.base_RNC_step+self.additional_MAE_steps,
                    parameter_sha256=state_hash(self.net.state_dict()),preprocessing_sha256=self.pre.digest(),
                    optimizer_tree_sha256=tree_hash(opt),rng_tree_sha256=tree_hash((nr,tr))))
            if progress:progress(self)
        if target_steps==self.additional_MAE_steps:checkpoint()
        update_seconds=[]
        for step in range(self.additional_MAE_steps+1,target_steps+1):
            update_started=time.perf_counter()
            order=self.rng.permutation(len(self.memory_ids));q=order[:32]
            s=order[32:128] if self.config['support_role']=='sampled96' else order[32:]
            self.net.train();optimizer.zero_grad(set_to_none=True)
            loss,value,diag,key_graph=self.episode(q,s)
            need(torch.isfinite(loss),'Finite actual FIT literal-MAE risk');loss.backward()
            gradients=[p.grad.flatten() for p in self.net.parameters() if p.grad is not None]
            need(gradients and all(torch.isfinite(g).all() for g in gradients),'Finite actual geometry gradients')
            qk,sk=key_graph
            need(qk.grad is not None and sk.grad is not None and torch.isfinite(qk.grad).all() and torch.isfinite(sk.grad).all(),'Actual query AND support geometry gradient paths')
            event=dict(step=step,additional_MAE_steps=step,base_RNC_step=self.base_RNC_step,
                total_parameter_updates=self.base_RNC_step+step,FIT_only=True,risk='literal_mae',
                support_role=self.config['support_role'],FIT_risk=float(loss.detach()),FIT_kernel_MAE=float(loss.detach()),
                gradient_norm=float(torch.cat(gradients).norm()),query_key_gradient_norm=float(qk.grad.norm()),
                support_key_gradient_norm=float(sk.grad.norm()),support_gradient_stopped=False,
                query_rows=32,support_rows=len(s),same_single_feature_encode_rows=len(q)+len(s),
                support_query_IDs_disjoint=True,query_ID_sha256=hashlib.sha256(self.memory_ids[q].tobytes()).hexdigest(),
                support_ID_sha256=hashlib.sha256(self.memory_ids[s].tobytes()).hexdigest(),**diag)
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);optimizer.step()
            self.additional_MAE_steps=step;self.completed_steps=step;self.key_cache=None;self.key_cache_parameter_sha256=None
            self.events.append(event)
            update_seconds.append(time.perf_counter()-update_started)
            if step in points:self.record(step,optimizer);checkpoint()
        return dict(completed_steps=self.additional_MAE_steps,base_RNC_step=self.base_RNC_step,
            additional_MAE_steps=self.additional_MAE_steps,total_parameter_updates=self.base_RNC_step+self.additional_MAE_steps,
            curves=self.curves,stage_events=self.events,engineering_update_seconds=update_seconds)
    def fit(self,x,y,selection=None,fixed=None,**kwargs):
        need(fixed is not None and selection is None,'Completed fixedadditionalbudget only')
        return self.advance(x,y,int(fixed),selection=None,fixed=True,**kwargs)

Model=WarmModel
def create(config):return WarmModel(config)
def configs():
    return [dict(id='W_'+role,method='warm_RNC_literal_MAE_support_role',origin='absolute_time',
        label_space='absolute_time',risk='literal_mae',support_role=role,policy_group='literal_mae_'+role,
        max_steps=32768,checkpoints=RUNG_POINTS,query_batch=32,context_size=96,
        temperature=2.,lr=.001,weight_decay=.0001,clip_norm=2.,minimum_observation_steps=1024,
        feature_only_encoder=True,literal_values=True,strict_stateful_warm_transition=True)
        for role in ('sampled96','all_fit_minus_Q32')]
