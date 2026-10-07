"""Continuous CPU training of the actual V32 model, with exact resumable state.

Longer training is an existing direction deepening, not a new architecture.
Official/outer labels never enter this module. Private checkpoint carries FIT memory.
"""
import copy
import hashlib
import os
import pickle
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common import metric
from column_runtime import Model as V32Model, Net, Preprocessor, DTYPE, state_hash

SCHEMA = 'actual_v32_continuation_cpu_v1'
RUNG_POINTS = [0,80,160,320,640,1280,2560,4096,6144,8192,10240,12288,
               14336,16384,20480,24576,28672,32768]

def atomic_pickle(path, value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.partial')
    t.write_bytes(pickle.dumps(value,protocol=5));os.replace(t,p)

class Model(V32Model):
    def initialize(self,x,y,seed):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if not hasattr(self,'fit_ids') or len(self.fit_ids)!=len(x):raise ValueError('IDs required')
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any() or len(x)<6:raise ValueError('FIT')
        torch.manual_seed(seed);c=self.config;self.pre=Preprocessor().fit(x)
        self.unit=y.mean(0);self.baseline=np.median(y,axis=0)
        target=(y[:,1:2]-x[:,23:24])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        labels=(y[:,1:2]-self.baseline[1])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        if not np.isfinite(target).all():raise ValueError('Legal own FIT OOF offset')
        order=np.argsort(self.fit_ids,kind='stable');self.memory_ids=self.fit_ids[order]
        self.memory_x=x[order].copy();self.memory_y=y[order].copy()
        self.memory_z,self.memory_cat=self.pre.transform(self.memory_x)
        self.memory_target=torch.tensor(labels[order],dtype=DTYPE)
        self.training_target=torch.tensor(target[order],dtype=DTYPE)
        self.net=Net(len(self.pre.categories),target.shape[1]);self.rng=np.random.default_rng(seed+91)
        self.panel_orders=[self.rng.permutation(len(x)) for _ in range(c['evaluation_panels'])]
        initial={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        self.initial_parameter_sha256=state_hash(initial)
        self.curves=[];self.events=[];self.best=-float('inf');self.steps=0
        self.selected_state=initial;self.completed_steps=0;self.seed=int(seed)
        return self

    def record(self,step,selection=None,fixed=False):
        self.net.eval()
        with torch.no_grad():values=self.fit_values().detach().numpy()
        p=self.decode(self.memory_x,values)
        q=np.arange(min(self.config['query_batch'],len(self.memory_x)//3))
        s=np.arange(len(q),min(len(self.memory_x),len(q)+self.config['context_size']))
        with torch.no_grad():_,aux,diag=self.episode(q,s)
        row=dict(step=step,training=metric(self.memory_y,p),auxiliary=float(aux.detach()),**diag,
            initial_parameter_sha256=self.initial_parameter_sha256,
            actual_parameter_sha256=state_hash(self.net.state_dict()),preprocessing_sha256=self.pre.digest(),
            FIT_support_queries_disjoint=True,query_labels_masked=True,
            FIT_metric_context_excludes_whole_diagnostic_query_chunk=True,
            floor_fraction=float(np.mean(p<=1e-6)))
        if not fixed and selection is not None:
            row['selection']=metric(np.asarray(selection[1]),self.predict(selection[0]));score=row['selection']['score']
        else:score=step
        self.curves.append(row)
        if score>self.best:
            self.best=score;self.steps=step
            self.selected_state={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        return row

    def advance(self,x,y,target_steps,selection=None,fixed=False,seed=20261002,
                checkpoint_path=None,parent_checkpoint=None,identity=None,progress=None):
        """Optimize to an absolute step, restoring original AdamW and episode RNG.

        fixed=True never opens selection. Outer only accepts this path. Checkpoints
        contain the latest state even when an earlier selected point is best.
        """
        c=dict(self.config);target_steps=int(target_steps)
        if not 0<=target_steps<=int(c['max_steps']):raise ValueError('Absolute rung budget')
        if parent_checkpoint:
            state=pickle.loads(Path(parent_checkpoint).read_bytes())
            if state['schema']!=SCHEMA or state['identity']!=identity:raise ValueError('Checkpoint identity mismatch')
            loaded=state['model']
            if loaded.config!=c or loaded.seed!=seed:raise ValueError('Checkpoint configuration/seed changed')
            if not np.array_equal(loaded.fit_ids,self.fit_ids) or not np.array_equal(loaded.query_ids,self.query_ids):raise ValueError('Checkpoint roles changed')
            if not np.array_equal(loaded.memory_x,np.asarray(x)[np.argsort(self.fit_ids,kind='stable')],equal_nan=True):raise ValueError('Checkpoint FIT changed')
            if not np.array_equal(loaded.memory_y,np.asarray(y)[np.argsort(self.fit_ids,kind='stable')]):raise ValueError('Checkpoint labels changed')
            self.__dict__=loaded.__dict__
            self.rng.bit_generator.state=state['numpy_rng'];torch.set_rng_state(state['torch_rng'])
            opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
            opt.load_state_dict(state['optimizer'])
        else:
            self.initialize(x,y,seed)
            self.record(0,selection,fixed)
            opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        if target_steps<self.completed_steps:raise ValueError('Cannot move backwards')
        points=set(c['checkpoints'])|{target_steps}
        def checkpoint():
            if checkpoint_path:
                self.net.eval()
                atomic_pickle(checkpoint_path,dict(schema=SCHEMA,identity=identity,model=self,
                    optimizer=copy.deepcopy(opt.state_dict()),numpy_rng=copy.deepcopy(self.rng.bit_generator.state),
                    torch_rng=torch.get_rng_state().clone(),completed_steps=self.completed_steps,
                    selected_steps=self.steps,latest_parameter_sha256=state_hash(self.net.state_dict()),
                    selected_parameter_sha256=state_hash(self.selected_state),preprocessing_sha256=self.pre.digest()))
            if progress:progress(self)
        if self.completed_steps==target_steps:checkpoint()
        for step in range(self.completed_steps+1,target_steps+1):
            order=self.rng.permutation(len(self.memory_x));count=min(c['query_batch'],len(self.memory_x)//3)
            q,s=order[:count],order[count:count+c['context_size']]
            if set(self.memory_ids[q])&set(self.memory_ids[s]):raise ValueError('Self/query support label')
            self.net.train();opt.zero_grad(set_to_none=True);value,aux,diag=self.episode(q,s)
            mae=(value-self.training_target[q]).abs().mean();loss=mae+c['auxiliary_weight']*aux
            if not torch.isfinite(loss):raise ValueError('Nonfinite FIT objective')
            loss.backward()
            def grad(prefix):
                a=[p.grad.flatten() for n,p in self.net.named_parameters() if n.startswith(prefix) and p.grad is not None]
                return float(torch.cat(a).norm()) if a else 0.
            self.events.append(dict(step=step,FIT_only=True,query_rows=count,support_rows=len(s),support_queries_disjoint=True,
                query_ID_sha256=hashlib.sha256(self.memory_ids[q].tobytes()).hexdigest(),support_ID_sha256=hashlib.sha256(self.memory_ids[s].tobytes()).hexdigest(),
                FIT_loss=float(loss.detach()),FIT_MAE=float(mae.detach()),auxiliary=float(aux.detach()),
                row_attention_gradient_norm=grad('icl_blocks'),feature_attention_gradient_norm=grad('row_blocks'),
                column_gradient_norm=grad('columns'),inducing_gradient_norm=grad('columns.0.inducing'),
                query_scaling_gradient_norm=grad('icl_blocks.0.gate'),label_gradient_norm=grad('column_label'),**diag))
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):raise ValueError('Gradient')
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step();self.completed_steps=step
            if step in points:
                self.record(step,selection,fixed);checkpoint()
        return dict(steps=self.steps,completed_steps=self.completed_steps,parameters=sum(p.numel() for p in self.net.parameters()),
                    curves=self.curves,stage_events=self.events)

    def select_for_inference(self):
        self.net.load_state_dict(self.selected_state);self.net.eval();return self

    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        """Conventional full-refit/export interface under the same frozen mechanism.

        A fixed export budget never consults selection; no optimizer/rng checkpoint
        is necessary when that full refit is executed in one uninterrupted process.
        """
        target=self.config['max_steps'] if fixed is None else int(fixed)
        history=self.advance(x,y,target,selection=selection,fixed=fixed is not None,seed=seed)
        self.select_for_inference();return history

def create(config):return Model(config)
