"""Two source-bound interventions on the actual row-only CPU context model.

An independent raw query readout and aligned lawful FIT residual labels are
causal factors, not a novel general algorithm or a pretrained TabPFN model.
"""
import copy,hashlib,pickle
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common import metric
from column_runtime import Net as OriginalNet,DTYPE,state_hash
from deep_model import Model as OriginalModel,atomic_pickle

SCHEMA='representation_recovery_cpu_v1'

def main_state_hash(net):
    return state_hash({n:p for n,p in net.state_dict().items() if not n.startswith('query_bypass.')})

class RecoveryNet(OriginalNet):
    def install_recovery(self,categories,enabled):
        # The complete original Net has already initialized under its original
        # seed. Additional parameters are allocated afterward in every arm.
        self.query_bypass=nn.Sequential(nn.Linear(21+categories+1,64),nn.GELU(),nn.Linear(64,1))
        nn.init.zeros_(self.query_bypass[-1].weight);nn.init.zeros_(self.query_bypass[-1].bias)
        self.bypass_enabled=bool(enabled)
    def forward(self,qz,qcat,sz,scat,sy,mechanism):
        if mechanism!='row_only':raise ValueError('Declared row-only base')
        value,aux,diag=super().forward(qz,qcat,sz,scat,sy,mechanism)
        if self.bypass_enabled:
            bypass=self.query_bypass(torch.cat([qz.reshape(len(qz),21),qcat],dim=1))
            value=value+bypass
            diag['query_bypass_RMS']=float(bypass.detach().square().mean().sqrt())
        else:
            # Exact original forward path, including gradients. This branch is
            # allocated but inactive, not equal active model capacity.
            diag['query_bypass_RMS']=0.
        diag['query_bypass_enabled']=self.bypass_enabled
        return value,aux,diag

class Model(OriginalModel):
    def initialize(self,x,y,seed):
        if self.config['origin']!='time' or self.config['mechanism']!='row_only':raise ValueError('Time row-only four-arm contract')
        for key in ('query_bypass','support_residual'):
            if type(self.config.get(key)) is not bool:raise ValueError('Explicit causal factor '+key)
        super().initialize(x,y,seed)
        self.original_initial_parameter_sha256=self.initial_parameter_sha256
        # Pure Python nn.Module subclass installation preserves every initialized
        # original tensor and its parameter ordering, then adds the new module.
        self.net.__class__=RecoveryNet
        self.net.install_recovery(len(self.pre.categories),self.config['query_bypass'])
        assert main_state_hash(self.net)==self.original_initial_parameter_sha256
        if self.config['support_residual']:
            self.memory_target=self.training_target.detach().clone()
        self.support_label_role='lawful_FIT_OOF_Time_residual' if self.config['support_residual'] else 'absolute_Time_centered_FIT_median'
        initial={n:p.detach().clone() for n,p in self.net.state_dict().items()}
        self.initial_parameter_sha256=state_hash(initial);self.selected_state=initial
        return self

    def record(self,step,selection=None,fixed=True):
        if selection is not None or not fixed:raise ValueError('Own-inner truth is evaluated only by external metric process')
        row=super().record(step,None,True)
        row.update(main_parameter_sha256=main_state_hash(self.net),original_initial_parameter_sha256=self.original_initial_parameter_sha256,support_label_role=self.support_label_role,
            worker_query_truth_physically_absent=True,query_labels_in_optimizer=False)
        return row

    def advance(self,x,y,target_steps,selection=None,fixed=True,seed=20261002,checkpoint_path=None,parent_checkpoint=None,identity=None,progress=None):
        if selection is not None or not fixed:raise ValueError('External selection only')
        c=dict(self.config);target_steps=int(target_steps)
        if not 0<=target_steps<=int(c['max_steps']):raise ValueError('Frozen rung budget')
        if parent_checkpoint:
            packet=pickle.loads(Path(parent_checkpoint).read_bytes())
            if packet['schema']!=SCHEMA or packet['identity']!=identity:raise ValueError('Checkpoint identity/source')
            loaded=packet['model']
            if loaded.config!=c or loaded.seed!=seed:raise ValueError('Changed config/seed')
            if not np.array_equal(loaded.fit_ids,self.fit_ids) or not np.array_equal(loaded.query_ids,self.query_ids):raise ValueError('Changed actual roles')
            order=np.argsort(self.fit_ids,kind='stable')
            if not np.array_equal(loaded.memory_x,np.asarray(x)[order],equal_nan=True) or not np.array_equal(loaded.memory_y,np.asarray(y)[order]):raise ValueError('FIT changed')
            if state_hash(loaded.net.state_dict())!=packet['latest_parameter_sha256']:raise ValueError('Latest tensor hash')
            self.__dict__=loaded.__dict__
            self.rng.bit_generator.state=packet['numpy_rng'];torch.set_rng_state(packet['torch_rng'])
            opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);opt.load_state_dict(packet['optimizer'])
        else:
            self.initialize(x,y,seed);self.record(0,None,True)
            opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        if target_steps<self.completed_steps:raise ValueError('Cannot reverse continuation')
        points=set(c['checkpoints'])|{target_steps}
        def checkpoint():
            if checkpoint_path:
                self.net.eval();atomic_pickle(checkpoint_path,dict(schema=SCHEMA,identity=identity,model=self,optimizer=copy.deepcopy(opt.state_dict()),numpy_rng=copy.deepcopy(self.rng.bit_generator.state),torch_rng=torch.get_rng_state().clone(),completed_steps=self.completed_steps,selected_steps=self.steps,latest_parameter_sha256=state_hash(self.net.state_dict()),selected_parameter_sha256=state_hash(self.selected_state),preprocessing_sha256=self.pre.digest(),main_parameter_sha256=main_state_hash(self.net)))
            if progress:progress(self)
        if self.completed_steps==target_steps:checkpoint()
        for step in range(self.completed_steps+1,target_steps+1):
            order=self.rng.permutation(len(self.memory_x));count=min(c['query_batch'],len(self.memory_x)//3)
            q,s=order[:count],order[count:count+c['context_size']]
            if set(self.memory_ids[q])&set(self.memory_ids[s]):raise ValueError('Self/query support label')
            self.net.train();opt.zero_grad(set_to_none=True);value,aux,diag=self.episode(q,s)
            mae=(value-self.training_target[q]).abs().mean();loss=mae+c['auxiliary_weight']*aux
            if not torch.isfinite(loss):raise ValueError('Nonfinite FIT risk')
            loss.backward()
            def grad(prefix):
                a=[p.grad.flatten() for n,p in self.net.named_parameters() if n.startswith(prefix) and p.grad is not None]
                return float(torch.cat(a).norm()) if a else 0.
            self.events.append(dict(step=step,FIT_only=True,query_rows=count,support_rows=len(s),support_queries_disjoint=True,
                query_ID_sha256=hashlib.sha256(self.memory_ids[q].tobytes()).hexdigest(),support_ID_sha256=hashlib.sha256(self.memory_ids[s].tobytes()).hexdigest(),
                FIT_loss=float(loss.detach()),FIT_MAE=float(mae.detach()),auxiliary=float(aux.detach()),row_attention_gradient_norm=grad('icl_blocks'),feature_attention_gradient_norm=grad('row_blocks'),column_gradient_norm=grad('columns'),inducing_gradient_norm=grad('columns.0.inducing'),query_scaling_gradient_norm=grad('icl_blocks.0.gate'),label_gradient_norm=grad('column_label'),query_bypass_gradient_norm=grad('query_bypass'),support_label_role=self.support_label_role,**diag))
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):raise ValueError('Nonfinite gradient')
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step();self.completed_steps=step
            if step in points:self.record(step,None,True);checkpoint()
        return dict(steps=self.steps,completed_steps=self.completed_steps,parameters=sum(p.numel() for p in self.net.parameters()),curves=self.curves,stage_events=self.events)

    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        if selection is not None or fixed is None:raise ValueError('Export accepts an externally frozen checkpoint budget, never selection truth')
        result=self.advance(x,y,int(fixed),fixed=True,seed=seed);self.select_for_inference();return result

def create(config):return Model(config)

def configs():
    rungs=[0,80,160,320,640,1280,2560,4096,6144,8192,10240,12288,14336,16384,20480,24576,28672,32768]
    return [dict(id=f'R_abs{int(not residual)}_bypass{int(bypass)}',method='representation_recovery',origin='time',mechanism='row_only',max_steps=32768,checkpoints=rungs,lr=.001,weight_decay=.0001,auxiliary_weight=.01,context_size=96,query_batch=32,evaluation_panels=2,line='representation_recovery_v1',query_bypass=bypass,support_residual=residual,initial_support_grace_steps=8192,fixed_learning_rate=True)
            for residual in (False,True) for bypass in (False,True)]
