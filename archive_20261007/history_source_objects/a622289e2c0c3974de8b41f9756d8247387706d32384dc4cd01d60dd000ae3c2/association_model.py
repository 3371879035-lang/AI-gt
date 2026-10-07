"""A self-derived FIT support-association margin risk, with ordinary risk control.

Both arms make the same two forwards, using identical FIT queries/supports and
a fixed nonidentity cyclic support-label derangement. Only the margin gradient
is enabled in the experimental arm. This can game wrong-branch error; correct
branch validation is the sole external reward. No pretrained model is used.
"""
import copy,hashlib,pickle
from pathlib import Path
import numpy as np
import torch
from torch import nn
from recovery_model import Model as RecoveryModel,main_state_hash
from column_runtime import state_hash
from deep_model import atomic_pickle

SCHEMA='context_association_margin_cpu_v1'
BETA=.1
MARGIN=.001

def derangement(n,step):
    if n<2:raise ValueError('At least two support identities')
    shift=1+(int(step)-1)%(n-1)
    index=torch.roll(torch.arange(n,dtype=torch.long),shifts=shift)
    if torch.any(index==torch.arange(n)):raise ValueError('Derangement fixed point')
    return index

def risk_terms(correct,wrong,target,beta=BETA,margin=MARGIN):
    if correct.shape!=wrong.shape or correct.shape!=target.shape:raise ValueError('Risk shape')
    if not all(torch.isfinite(x).all() for x in (correct,wrong,target)):raise ValueError('Finite FIT risk')
    if not np.isfinite(beta) or not 0<=beta<=1 or not np.isfinite(margin) or margin<=0:raise ValueError('Declared risk constants')
    right=(correct-target).abs().mean();bad=(wrong-target).abs().mean()
    hinge=torch.relu(correct.new_tensor(float(margin))+right-bad)
    return right+float(beta)*hinge,right,bad,hinge

def tree_hash(value):
    """Canonical optimizer/RNG identity; pickle tensor storage IDs are not used."""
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

class Model(RecoveryModel):
    def initialize(self,x,y,seed):
        c=self.config
        if c.get('association_risk') not in ('ordinary_two_forward','margin_association'):raise ValueError('Declared association risk')
        if c.get('query_bypass') is not False or c.get('support_residual') is not True:raise ValueError('One residual-label/no-bypass graph')
        if c.get('association_beta')!=BETA or c.get('association_margin')!=MARGIN:raise ValueError('Fixed source-bound constants')
        super().initialize(x,y,seed)
        self.association_beta=BETA;self.association_margin=MARGIN
        return self

    def paired_episode(self,q,s,step):
        if set(self.memory_ids[q])&set(self.memory_ids[s]):raise ValueError('FIT query/support IDs overlap')
        pi=derangement(len(s),step)
        args=(self.memory_z[q],self.memory_cat[q],self.memory_z[s],self.memory_cat[s])
        sy=self.memory_target[s]
        correct,aux,diag=self.net(*args,sy,self.config['mechanism'])
        wrong,wrong_aux,_=self.net(*args,sy[pi],self.config['mechanism'])
        # Both forwards occur in both arms. The ordinary objective remains the
        # actual old risk, and the second forward contributes diagnostics only.
        experimental,right,bad,hinge=risk_terms(correct,wrong,self.training_target[q],BETA,MARGIN)
        primary=right+self.config['auxiliary_weight']*aux
        loss=primary+BETA*hinge if self.config['association_risk']=='margin_association' else primary
        diagnostic=dict(correct_FIT_MAE=float(right.detach()),wrong_FIT_MAE=float(bad.detach()),
            association_gap=float((bad-right).detach()),association_hinge=float(hinge.detach()),
            association_hinge_active=bool(hinge.detach()>0),association_risk=self.config['association_risk'],
            association_beta=BETA,association_margin=MARGIN,wrong_branch_gradient_enabled=self.config['association_risk']=='margin_association',
            forward_count=2,wrong_auxiliary_diagnostic=float(wrong_aux.detach()),
            matched_query_support_forward_roles=True,deranged_support_ID_fraction=1.,
            actual_label_value_changed_fraction=float((sy[pi]!=sy).to(torch.float32).mean()),
            derangement_sha256=hashlib.sha256(pi.numpy().tobytes()).hexdigest(),
            wrong_minus_correct_prediction_RMS=float((wrong-correct).detach().square().mean().sqrt()))
        return loss,right,aux,diag,diagnostic

    def record(self,step,selection=None,fixed=True):
        row=super().record(step,selection,fixed)
        q=np.arange(min(self.config['query_batch'],len(self.memory_x)//3))
        s=np.arange(len(q),min(len(self.memory_x),len(q)+self.config['context_size']))
        with torch.no_grad():_,_,_,_,d=self.paired_episode(q,s,max(1,step))
        row.update(d,only_correct_branch_used_for_inference=True,margin_loss_not_external_reward=True)
        return row

    def advance(self,x,y,target_steps,selection=None,fixed=True,seed=20261002,checkpoint_path=None,parent_checkpoint=None,identity=None,progress=None):
        if selection is not None or not fixed:raise ValueError('Own-inner truth external to worker/model')
        c=dict(self.config);target_steps=int(target_steps)
        if not 0<=target_steps<=int(c['max_steps']):raise ValueError('Frozen rung')
        if parent_checkpoint:
            packet=pickle.loads(Path(parent_checkpoint).read_bytes())
            if packet['schema']!=SCHEMA or packet['identity']!=identity:raise ValueError('Resume source/data/graph identity')
            loaded=packet['model']
            if loaded.config!=c or loaded.seed!=seed:raise ValueError('Changed config or seed')
            if not np.array_equal(loaded.fit_ids,self.fit_ids) or not np.array_equal(loaded.query_ids,self.query_ids):raise ValueError('Changed role IDs')
            order=np.argsort(self.fit_ids,kind='stable')
            if not np.array_equal(loaded.memory_x,np.asarray(x)[order],equal_nan=True) or not np.array_equal(loaded.memory_y,np.asarray(y)[order]):raise ValueError('Changed FIT')
            if state_hash(loaded.net.state_dict())!=packet['latest_parameter_sha256']:raise ValueError('Changed latest tensor state')
            if tree_hash(packet['optimizer'])!=packet['optimizer_tree_sha256'] or tree_hash((packet['numpy_rng'],packet['torch_rng']))!=packet['rng_tree_sha256']:raise ValueError('Changed optimizer or RNG')
            self.__dict__=loaded.__dict__;self.rng.bit_generator.state=packet['numpy_rng'];torch.set_rng_state(packet['torch_rng'])
            opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);opt.load_state_dict(packet['optimizer'])
        else:
            self.initialize(x,y,seed);self.record(0,None,True)
            opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        if target_steps<self.completed_steps:raise ValueError('Cannot reverse continuation')
        points=set(c['checkpoints'])|{target_steps}
        def checkpoint():
            if checkpoint_path:
                self.net.eval();optimizer=copy.deepcopy(opt.state_dict());nr=copy.deepcopy(self.rng.bit_generator.state);tr=torch.get_rng_state().clone()
                atomic_pickle(checkpoint_path,dict(schema=SCHEMA,identity=identity,model=self,optimizer=optimizer,numpy_rng=nr,torch_rng=tr,
                    completed_steps=self.completed_steps,selected_steps=self.steps,latest_parameter_sha256=state_hash(self.net.state_dict()),
                    selected_parameter_sha256=state_hash(self.selected_state),preprocessing_sha256=self.pre.digest(),main_parameter_sha256=main_state_hash(self.net),
                    optimizer_tree_sha256=tree_hash(optimizer),rng_tree_sha256=tree_hash((nr,tr))))
            if progress:progress(self)
        if self.completed_steps==target_steps:checkpoint()
        for step in range(self.completed_steps+1,target_steps+1):
            order=self.rng.permutation(len(self.memory_x));count=min(c['query_batch'],len(self.memory_x)//3)
            q,s=order[:count],order[count:count+c['context_size']]
            self.net.train();opt.zero_grad(set_to_none=True);loss,mae,aux,diag,association=self.paired_episode(q,s,step)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward()
            def grad(prefix):
                a=[p.grad.flatten() for n,p in self.net.named_parameters() if n.startswith(prefix) and p.grad is not None]
                return float(torch.cat(a).norm()) if a else 0.
            self.events.append(dict(step=step,FIT_only=True,query_rows=count,support_rows=len(s),support_queries_disjoint=True,
                query_ID_sha256=hashlib.sha256(self.memory_ids[q].tobytes()).hexdigest(),support_ID_sha256=hashlib.sha256(self.memory_ids[s].tobytes()).hexdigest(),
                FIT_loss=float(loss.detach()),FIT_MAE=float(mae.detach()),auxiliary=float(aux.detach()),
                row_attention_gradient_norm=grad('icl_blocks'),feature_attention_gradient_norm=grad('row_blocks'),column_gradient_norm=grad('columns'),
                inducing_gradient_norm=grad('columns.0.inducing'),query_scaling_gradient_norm=grad('icl_blocks.0.gate'),label_gradient_norm=grad('column_label'),
                query_bypass_gradient_norm=grad('query_bypass'),support_label_role=self.support_label_role,**diag,**association))
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):raise ValueError('Nonfinite gradients')
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step();self.completed_steps=step
            if step in points:self.record(step,None,True);checkpoint()
        return dict(steps=self.steps,completed_steps=self.completed_steps,parameters=sum(p.numel() for p in self.net.parameters()),curves=self.curves,stage_events=self.events)

def create(config):return Model(config)

def configs():
    points=[0,80,160,320,640,1280,2560,4096,6144,8192,10240,12288,14336,16384,20480,24576,28672,32768]
    return [dict(id='A_'+risk,method='context_association_risk',origin='time',mechanism='row_only',max_steps=32768,checkpoints=points,
        lr=.001,weight_decay=.0001,auxiliary_weight=.01,context_size=96,query_batch=32,evaluation_panels=2,line='context_association_risk_v1',
        query_bypass=False,support_residual=True,initial_support_grace_steps=8192,fixed_learning_rate=True,
        association_risk=risk,association_beta=BETA,association_margin=MARGIN) for risk in ('ordinary_two_forward','margin_association')]
