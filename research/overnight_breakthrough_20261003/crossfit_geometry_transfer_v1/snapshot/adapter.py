"""Known V36 encoder/response label-role transfer to the canonical RNC kernel.

Two cold own-role encoders. Self/disjoint are fixed decoders of the same actual
two encoders, never independent model fits or post-hoc mixing choices.
"""
from pathlib import Path
import copy,hashlib,json,pickle,tempfile
import numpy as np
import torch
import canonical_adapter as canonical
from model import literal_kernel,id_allowed_mask,state_hash
from common import metric
SCHEMA='cold_RNC_equal_role_literal_decoder_transfer_v1'
RUNG_POINTS=[0,256,1024,2048,4096,8192]
def need(v,m):
    if not v:raise ValueError(m)
tree_hash=canonical.tree_hash
def partition(ids,seed):
    ids=np.asarray(ids);order=np.argsort(ids,kind='stable');order=order[np.random.default_rng(seed+361).permutation(len(order))]
    k=len(order)//2;return order[:2*k:2],order[1:2*k:2],order[2*k:]
def configs():
    return [dict(id='H_cold_RNC_disjoint_literal',method='known_V36_label_role_RNC_literal_transfer',origin='absolute_time',label_space='absolute_time',risk='rnc',policy_group='disjoint_literal',
        max_steps=8192,checkpoints=RUNG_POINTS,minimum_observation_steps=2048,lr=.001,weight_decay=.0001,temperature=2.,query_batch=32,context_size=96,
        main_decoder='disjoint',paired_decoder='self',fixed_swap_average=.5,role_seed_offset=361,odd_remainder='unused_last_labelblind_permutation_ID',cold_roles=True)]
class Model:
    def __init__(self,config):
        self.config=dict(config);c=self.config
        need(c==configs()[0],'Exactly declared fixed known-mechanism transfer')
    def bind_ids(self,fit_ids,query_ids):
        f,q=np.asarray(fit_ids),np.asarray(query_ids)
        need(f.ndim==q.ndim==1 and len(set(f))==len(f) and len(set(q))==len(q) and not set(f)&set(q),'Unique actual disjoint roles')
        self.fit_ids=f.copy();self.query_ids=q.copy();return self
    def _data(self,x,y):
        x,y=np.asarray(x,float),np.asarray(y,float)
        need(x.shape==(len(self.fit_ids),24) and y.shape==(len(x),2) and len(x)>=256,'Official FIT shapes and128 perrole')
        need(np.isfinite(x[:,:22]).all() and np.isnan(x[:,23]).all() and np.isfinite(x[:,22]).all() and (x[:,22]>0).all(),'Raw22/oldIron; Timeparent physically absent')
        need(np.isfinite(y).all() and (y>0).all(),'Positive own-FIT labels')
        return x,y
    def initialize(self,x,y,seed,identity):
        need(not hasattr(self,'encoders'),'Cold initialization once, never an old label-seen parent')
        x,y=self._data(x,y);self.seed=int(seed);self.identity=copy.deepcopy(identity)
        a,e,d=partition(self.fit_ids,seed);self.role_indices=[a,e];self.dropped_indices=d
        self.role_ids=[self.fit_ids[ix].copy() for ix in (a,e)];self.dropped_ids=self.fit_ids[d].copy()
        need(len(a)==len(e) and not set(self.role_ids[0])&set(self.role_ids[1]) and len(d)==len(x)%2,'Equal source/response roles and explicit unused odd remainder')
        self.fit_x=x.copy();self.fit_y=y.copy();self.encoders=[];self.branch_packets=[];self.curves=[];self.events=[];self.completed_steps=0
        cfg=next(c for c in canonical.configs() if c['origin']=='absolute_time' and c['risk']=='rnc')
        cfg=copy.deepcopy(cfg);cfg['max_steps']=8192;cfg['checkpoints']=RUNG_POINTS
        for ix in (a,e):self.encoders.append(canonical.create(cfg).bind_ids(self.fit_ids[ix],self.query_ids))
    def _branch_identity(self,b):
        return dict(paired_identity=self.identity,branch=b,role_ID_sha256=tree_hash(self.role_ids[b]),risk='RNC_own_role_only',no_other_role_labels_in_optimizer=True)
    def state_summary(self):
        need(len(self.branch_packets)==2,'Both real cold branch states completed')
        for b,p in enumerate(self.branch_packets):
            m=self.encoders[b]
            need(p['completed_steps']==m.completed_steps==self.completed_steps,'Actual paired branch counters')
            need(state_hash(m.net.state_dict())==p['parameter_sha256'] and m.pre.digest()==p['preprocessing_sha256'],'Actual branch network/preprocessing')
            need(tree_hash(p['optimizer'])==p['optimizer_tree_sha256'] and tree_hash((p['numpy_rng'],p['torch_rng']))==p['rng_tree_sha256'],'Complete branchAdamW/RNG')
            need(tree_hash(m.rng.bit_generator.state)==tree_hash(p['numpy_rng']),'Real branch sampler RNG')
            need(np.array_equal(m.unit,self.fit_y[self.role_indices[b]].mean(0)) and np.array_equal(m.memory_ids,np.sort(self.role_ids[b])),'Ownrole labels/statistics only')
            need(not set(m.memory_ids)&set(self.role_ids[1-b]),'Opposite role absent encoder memory')
            if self.completed_steps:
                steps=[int(v['step'].item()) for v in p['optimizer']['state'].values()]
                need(steps and min(steps)==max(steps)==self.completed_steps,'Actual inherited coldAdamW step')
        return dict(parameter_sha256=tree_hash([state_hash(m.net.state_dict()) for m in self.encoders]),
            preprocessing_sha256=tree_hash([m.pre.digest() for m in self.encoders]),
            optimizer_tree_sha256=tree_hash([p['optimizer'] for p in self.branch_packets]),rng_tree_sha256=tree_hash([(p['numpy_rng'],p['torch_rng']) for p in self.branch_packets]),
            role_partition_sha256=tree_hash((self.role_ids,self.dropped_ids)),completed_steps=self.completed_steps,total_optimizer_updates=2*self.completed_steps)
    def _values(self,b,qx,qids,memory_role,exclude_query_chunk=False):
        m=self.encoders[b];ix=self.role_indices[memory_role];ix=ix[np.argsort(self.fit_ids[ix],kind='stable')];ids=self.fit_ids[ix];mx=self.fit_x[ix];my=self.fit_y[ix]
        # Other-role labels are accessed here ONLY as literal response values.
        # This inference path is no_grad and never feeds RNC/optimizer/unit/pre.
        z,cat=m.pre.transform(mx);qz,qcat=m.pre.transform(qx);out=[]
        with torch.no_grad():
            support=torch.cat([m.net.encode(z[i:i+128],cat[i:i+128]) for i in range(0,len(ix),128)])
            target=torch.tensor(my[:,1:2]/m.unit[1],dtype=torch.float32)
            for i in range(0,len(qx),64):
                qi=qids[i:i+64];mask=id_allowed_mask(qi,ids,qi if exclude_query_chunk else None)
                keys=m.net.encode(qz[i:i+64],qcat[i:i+64]);v,w=literal_kernel(keys,support,target,mask=mask);out.append(v.numpy()*m.unit[1])
        return np.concatenate(out)[:,0]
    def _branches(self,x,ids,exclude_query_chunk=False):
        x,ids=np.asarray(x,float),np.asarray(ids);need(x.shape==(len(ids),24) and len(set(ids))==len(ids),'Only actual features/queryIDs')
        need(np.isfinite(x[:,22]).all() and (x[:,22]>0).all() and np.isnan(x[:,23]).all(),'FrozenIron and absentTimeparent')
        output={}
        for mode in ('self','disjoint'):
            values=[self._values(b,x,ids,b if mode=='self' else 1-b,exclude_query_chunk) for b in (0,1)]
            output[mode]=np.maximum(np.c_[x[:,22],.5*values[0]+.5*values[1]],1e-6)
        return output
    def predict_branches(self,x,query_ids=None):
        ids=self.query_ids if query_ids is None else np.asarray(query_ids)
        need(not set(ids)&set(self.fit_ids),'Real heldout query absent all FIT roles including unusedID')
        return self._branches(x,ids)
    def predict(self,x,query_ids=None):return self.predict_branches(x,query_ids)['disjoint']
    def _record(self):
        out=self._branches(self.fit_x,self.fit_ids,True);summary=self.state_summary()
        used=np.sort(np.concatenate(self.role_indices))
        row=dict(step=self.completed_steps,
            source_role_counts=[len(r) for r in self.role_ids],unused_role_count=len(self.dropped_ids),training_metric_rows=len(used),unused_rows_in_training_metric=False,training={k:metric(self.fit_y[used],v[used]) for k,v in out.items()},
            branch_last_training_curve=[copy.deepcopy(m.curves[-1]) for m in self.encoders],encoder_other_role_label_access=False,
            decoder_only_opposite_role_values=True,fixed_swap_average=.5,self_is_paired_diagnostic_not_reward=True,**summary)
        self.curves.append(row)
    def advance(self,x,y,target_steps,selection=None,fixed=True,seed=20261003,checkpoint_path=None,parent_checkpoint=None,identity=None,progress=None):
        need(selection is None and fixed is True and identity is not None,'Query truth external; stable newsource identity')
        target_steps=int(target_steps);need(0<=target_steps<=8192,'Fixed administrative hardcap')
        if parent_checkpoint:
            packet=pickle.loads(Path(parent_checkpoint).read_bytes());need(packet['schema']==SCHEMA and packet['identity']==identity,'Strict source/config/data role resume')
            m=packet['model'];need(type(m) is Model and m.config==self.config and m.seed==seed and m.identity==identity,'New paired graph/seed/identity')
            need(np.array_equal(m.fit_ids,self.fit_ids) and np.array_equal(m.query_ids,self.query_ids),'Exact bound roles')
            need(np.array_equal(m.fit_x,np.asarray(x,float),equal_nan=True) and np.array_equal(m.fit_y,np.asarray(y,float)),'Actual FIT values unchanged')
            need(m.state_summary()==packet['state_summary'],'Source-bound paired network/AdamW/RNG state unchanged')
            self.__dict__=m.__dict__
        else:self.initialize(x,y,seed,identity)
        need(target_steps>=self.completed_steps,'No rewind/restart')
        old=self.completed_steps
        with tempfile.TemporaryDirectory(prefix='role_checkpoint_') as td:
            for b,ix in enumerate(self.role_indices):
                path=Path(td)/('branch'+str(b)+'.pkl');parent=None
                if len(self.branch_packets)>b:
                    canonical.atomic_pickle(path,self.branch_packets[b]);parent=path
                self.encoders[b].advance(self.fit_x[ix],self.fit_y[ix],target_steps,selection=None,fixed=True,seed=seed,
                    checkpoint_path=path,parent_checkpoint=parent,identity=self._branch_identity(b))
                packet=pickle.loads(path.read_bytes())
                if len(self.branch_packets)>b:self.branch_packets[b]=packet
                else:self.branch_packets.append(packet)
        self.completed_steps=target_steps;self.total_optimizer_updates=2*target_steps
        for step in range(old+1,target_steps+1):self.events.append(dict(step=step,total_optimizer_updates=2*step,branch_events=[copy.deepcopy(m.events[step-1]) for m in self.encoders],other_role_targets_absent_each_encoder=True))
        if not self.curves or self.curves[-1]['step']!=target_steps:self._record()
        summary=self.state_summary()
        if checkpoint_path:canonical.atomic_pickle(checkpoint_path,dict(schema=SCHEMA,identity=copy.deepcopy(identity),model=self,completed_steps=self.completed_steps,total_optimizer_updates=2*self.completed_steps,state_summary=summary,**{k:v for k,v in summary.items() if k not in ('completed_steps','total_optimizer_updates')}))
        if progress:progress(self)
        return dict(completed_steps=self.completed_steps,total_optimizer_updates=2*self.completed_steps,curves=self.curves,stage_events=self.events,**{k:v for k,v in summary.items() if k not in ('completed_steps','total_optimizer_updates')})
def create(config):return Model(config)
