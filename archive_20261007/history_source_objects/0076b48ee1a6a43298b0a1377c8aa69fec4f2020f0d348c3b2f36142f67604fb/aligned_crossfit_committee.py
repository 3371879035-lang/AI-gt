"""Disjoint teacher/meta-fit committees serve the exact teachers used for training.

This changes the training/serving graph of batch44. Each gate sees targets only
for rows excluded from its own teachers. Query data never fit either component.
The committee correction is anchored at the matching lawful W07 parent.
"""
import copy, hashlib, json, types
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import KFold
from crossfit_disagreement_routing import (DEFAULTS, BoundExperts, DisagreementGate,
    digest_array, routing_objective)
from member_objective import JointNetwork
from model_common import Preprocessor, threads
from projection_ridge_response import TIME_FIELDS


class FrozenTeacherSet:
    def __init__(self, checkpoints, sources, names, seed):
        self.checkpoints=copy.deepcopy(checkpoints);self.sources=list(sources)
        self.names=list(names);self.seed=int(seed);self.construct()
    def construct(self):
        self.net=JointNetwork(self.checkpoints,self.sources,self.names,
            np.ones(len(self.checkpoints)),self.seed,True).eval()
        for p in self.net.parameters():p.requires_grad_(False)
    def values(self,x):
        self.net.eval()
        with torch.no_grad():return self.net.values(self.net.inputs(x)).numpy().astype(float)
    def export(self):return {k:v for k,v in self.__dict__.items() if k!='net'}
    @classmethod
    def restore(cls,s):return cls(s['checkpoints'],s['sources'],s['names'],s['seed'])


def rebuild_committees(x,y,names,recipe_checkpoints,sources,fit_idx,seed,callback=None):
    if len(x)<45 or len(fit_idx)!=len(x):raise ValueError('Insufficient scoped fit')
    oof=np.empty((len(x),len(sources)));seen=np.zeros(len(x),int)
    groups=[];traces=[]
    for k,(teacher_idx,gate_idx) in enumerate(KFold(3,shuffle=True,random_state=seed).split(x)):
        cps=[]
        for j,(cp,source) in enumerate(zip(recipe_checkpoints,sources)):
            if callback:callback()
            module=types.ModuleType('_own_teacher');exec(compile(source,'<sealed-own-teacher>','exec'),module.__dict__)
            pred,meta=module.fit_predict(copy.deepcopy(cp['recipe']),x[teacher_idx],y[teacher_idx],x[gate_idx],
                seed=int(cp['seed']),feature_names=names)
            if not hasattr(module,'EXPORTED_CHECKPOINT'):raise ValueError('Missing exact teacher export')
            saved=copy.deepcopy(module.EXPORTED_CHECKPOINT)
            if saved['cols']!=[1] or saved['seed']!=int(cp['seed']):raise ValueError('Wrong exported teacher')
            cps.append(saved);oof[gate_idx,j]=pred[:,1]
            traces.append(dict(component=k,member=j,teacher_fit_rows=len(teacher_idx),meta_fit_rows=len(gate_idx),
                teacher_fit_global_sha256=digest_array(np.asarray(fit_idx)[teacher_idx]),
                meta_fit_global_sha256=digest_array(np.asarray(fit_idx)[gate_idx]),
                source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                recipe_sha256=hashlib.sha256(json.dumps(cp['recipe'],sort_keys=True).encode()).hexdigest(),
                teacher_training_arrays_sha256=meta['training_data_sha256'],
                own_inner_selected_epochs=meta['inner']['selected_epochs'],selected_epochs=meta['selected_epochs'],
                saved_state_sha256=meta['fitted_state_sha256'],meta_labels_not_passed_to_teacher=True))
        teachers=FrozenTeacherSet(cps,sources,names,seed)
        # The export is the actual freshly refitted function, not a full-fit substitute.
        restored=teachers.values(x[gate_idx])
        np.testing.assert_allclose(restored,oof[gate_idx],rtol=2e-6,atol=2e-5)
        groups.append((gate_idx.copy(),teachers));seen[gate_idx]+=1
    if not np.all(seen==1):raise ValueError('Meta-fit coverage must be exactly once')
    return oof,groups,traces


class AlignedCommittee:
    def __init__(self,c,prep,columns,groups,gates,scale,epochs=(0,0)):
        self.config=c;self.prep=prep;self.columns=columns;self.groups=groups
        self.gates=gates;self.scale=float(scale);self.epochs=list(epochs)
    def z(self,x):return self.prep.transform(x)[:,self.columns].copy()
    def predict_route(self,x,parent,control=False):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Finite matching parent required')
        out=np.asarray(parent,float).copy()
        if self.epochs[int(control)]==0:return out
        z=torch.from_numpy(self.z(x));deltas=[]
        for (_,teachers),gate in zip(self.groups,self.gates):
            gate.eval();v=teachers.values(x);d=torch.tensor((v-v.mean(1,keepdims=True))/self.scale,dtype=torch.float64)
            with torch.no_grad():deltas.append(gate(z,d,control).numpy()*self.scale)
        out[:,1]=(out[:,1]+np.mean(deltas,axis=0)).clip(1e-3)
        return out
    def predict(self,x,parent=None):return self.predict_route(x,parent)
    def predict_control(self,x,parent=None):return self.predict_route(x,parent,True)
    def save(self,path):
        torch.save(dict(config=self.config,prep=self.prep.__dict__,columns=self.columns,scale=self.scale,epochs=self.epochs,
            groups=[dict(meta_ids=ids,teachers=t.export()) for ids,t in self.groups],
            states=[g.state_dict() for g in self.gates]),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
        groups=[(a['meta_ids'],FrozenTeacherSet.restore(a['teachers'])) for a in v['groups']];gates=nn.ModuleList()
        for (_,t),state in zip(groups,v['states']):
            g=DisagreementGate(len(v['columns']),len(t.checkpoints),v['config']['gate_width']);g.load_state_dict(state);gates.append(g)
        return cls(v['config'],prep,v['columns'],groups,gates,v['scale'],v['epochs'])


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection XOR fixed refit required')
    if set(config)-set(DEFAULTS)-{'warm_entries','fit_idx','query_idx'}:raise ValueError('Unknown configuration')
    c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
    if any(c[k]!=DEFAULTS[k] for k in DEFAULTS):raise ValueError('Fixed recipe, no parameter grid')
    x,y,parent,query_x,query_parent=[np.asarray(a,float) for a in (x,y,parent,query_x,query_parent)]
    if x.shape!=(len(x),22) or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):raise ValueError('Wrong shape')
    if not all(np.isfinite(a).all() for a in (x,y,parent,query_x,query_parent)) or (y<=0).any():raise ValueError('Finite positive data required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Wrong inner labels')
    # Check all original metadata/identities, but use only declared recipes/source.
    bound=BoundExperts(config,x,query_x,names,seed)
    oof,groups,traces=rebuild_committees(x,y,names,bound.checkpoints,bound.sources,config['fit_idx'],seed,callback)
    del bound
    prep=Preprocessor(x,names,0)
    columns=[i for i,j in enumerate(prep.num_indices) if names[j] in TIME_FIELDS]+list(range(21,prep.output_dim))
    torch.manual_seed(seed);gates=nn.ModuleList([DisagreementGate(len(columns),oof.shape[1],c['gate_width']) for _ in groups])
    scale=max(float((y[:,1]-parent[:,1]).std()),1e-3)
    model=AlignedCommittee(c,prep,columns,groups,gates,scale)
    z=torch.from_numpy(model.z(x));d=torch.tensor((oof-oof.mean(1,keepdims=True))/scale,dtype=torch.float64)
    pt=torch.tensor(parent[:,1],dtype=torch.float64);truth=torch.tensor(y[:,1],dtype=torch.float64)
    qz=torch.from_numpy(model.z(query_x));qp=torch.tensor(query_parent[:,1],dtype=torch.float64)
    qds=[]
    for _,teachers in groups:
        v=teachers.values(query_x);qds.append(torch.tensor((v-v.mean(1,keepdims=True))/scale,dtype=torch.float64))
    opts=[torch.optim.AdamW(g.parameters(),lr=c['lr'],weight_decay=c['weight_decay']) for g in gates]
    rng=np.random.default_rng(seed);chosen=[0,0];stale=[0,0]
    best=[float(abs(query_parent[:,1]-selection_y[:,1]).mean())]*2 if selection_y is not None else [float('inf')]*2
    saved=[[copy.deepcopy(g.context.state_dict()) for g in gates],[g.global_weights.detach().clone() for g in gates]]
    maxepoch=c['max_epochs'] if selected_settings is None else max(int(selected_settings['epochs']),int(selected_settings['global_control_epochs']))
    if not 0<=maxepoch<=160:raise ValueError('Epoch cap')
    curves=[dict(epoch=0,teacher_rebuilds=traces,meta_fit_coverage_once=True,
        train_disagreement_std=float((oof-oof.mean(1,keepdims=True)).std()),
        exact_same_teacher_functions_for_meta_fit_and_query=True,
        teacher_full_fit_substitution=False,identity_inner_MAE=best[0] if selection_y is not None else None)]
    for epoch in range(1,maxepoch+1):
        if callback:callback()
        for (meta_ids,_),g,opt in zip(groups,gates,opts):
            g.train()
            for ids in np.array_split(rng.permutation(meta_ids),max(1,int(np.ceil(len(meta_ids)/c['batch_size'])))):
                opt.zero_grad(set_to_none=True);loss=0.
                for j in (0,1):
                    budget=maxepoch if selection_y is not None else int(selected_settings['epochs'] if j==0 else selected_settings['global_control_epochs'])
                    if epoch<=budget:loss=loss+routing_objective(g,z[ids],d[ids],pt[ids],truth[ids],scale,bool(j))
                if not isinstance(loss,torch.Tensor):continue
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                loss.backward();nn.utils.clip_grad_norm_(g.context.parameters(),5);nn.utils.clip_grad_norm_([g.global_weights],5);opt.step()
        row=dict(epoch=epoch)
        for g in gates:g.eval()
        with torch.no_grad():
            for j in (0,1):
                errors=[];qdelta=[]
                for (ids,_),g,qd in zip(groups,gates,qds):
                    p=(pt[ids]+scale*g(z[ids],d[ids],bool(j))).clamp_min(1e-3)
                    errors.append((p-truth[ids]).abs().sum().item());qdelta.append(g(qz,qd,bool(j)))
                row['meta_fit_MAE_'+str(j)]=float(sum(errors)/len(x))
                if selection_y is not None:
                    p=(qp+scale*torch.stack(qdelta).mean(0)).clamp_min(1e-3).numpy()
                    err=float(abs(p-selection_y[:,1]).mean());row['selection_target_MAE_'+str(j)]=err
                    if err<best[j]-1e-10:
                        chosen[j]=epoch;best[j]=err;stale[j]=0
                        saved[j]=[copy.deepcopy(g.context.state_dict()) for g in gates] if j==0 else [g.global_weights.detach().clone() for g in gates]
                    else:stale[j]+=1
            row['context_weight_variation']=float(np.mean([g.context(z).std(0,unbiased=False).mean().item() for g in gates]))
        curves.append(row)
        if selection_y is not None and min(stale)>=c['patience']:break
    if selection_y is not None:
        for g,state,w in zip(gates,saved[0],saved[1]):g.context.load_state_dict(state);g.global_weights.data.copy_(w)
        model.epochs=chosen
    else:model.epochs=[int(selected_settings['epochs']),int(selected_settings['global_control_epochs'])]
    settings={**c,'epochs':model.epochs[0],'global_control_epochs':model.epochs[1],
        'same_teacher_functions_for_fit_and_serving':True,'disjoint_teacher_and_gate_labels':True,
        'warm_checkpoints_used_only_for_declared_recipes':True,'committee_members':3,'teacher_members_per_committee':oof.shape[1],
        'not_full19_W07':True,'epoch0_exact_parent':True,'official_scores_used':False,'outer_labels_used':False}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings=settings,curves=curves)
