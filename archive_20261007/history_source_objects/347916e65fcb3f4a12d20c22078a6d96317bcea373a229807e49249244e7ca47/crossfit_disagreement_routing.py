"""Fit-crossfitted, input-conditional signed routing of lawful expert disagreement.
No query teacher labels, no deployment teacher for validation, no output shifts.
"""
import copy,hashlib,json,types
from pathlib import Path
import numpy as np,torch
from torch import nn
from sklearn.model_selection import KFold
from model_common import Preprocessor,threads
from member_objective import JointNetwork,_validate_scope,_verified
from projection_ridge_response import TIME_FIELDS
DEFAULTS=dict(max_epochs=160,patience=30,lr=.003,weight_decay=.001,batch_size=128,gate_width=16,crossfit_folds=3)

def digest_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def crossfit_members(x,y,names,checkpoints,sources,fit_idx,seed,callback=None,trainer=None):
    """Each row's member prediction excludes that row from ALL teacher fitting/stopping."""
    if len(x)<45 or len(fit_idx)!=len(x):raise ValueError('At least45 scoped fit rows required')
    splits=list(KFold(3,shuffle=True,random_state=seed).split(x));out=np.empty((len(x),len(checkpoints)));seen=np.zeros(len(x),int);traces=[]
    for k,(tr,va) in enumerate(splits):
        if np.intersect1d(tr,va).size:raise ValueError('Crossfit overlap')
        for j,(cp,source) in enumerate(zip(checkpoints,sources)):
            if callback:callback()
            module=types.ModuleType('_sealed_local_teacher');exec(compile(source,'<fit_local_teacher>','exec'),module.__dict__)
            recipe=copy.deepcopy(cp['recipe'])
            # Prespecified architecture/maximum budget only. Every subfold's
            # selected epoch is rebuilt on its complement, excluding heldout rows.
            call=module.fit_predict if trainer is None else trainer
            pred,meta=call(recipe,x[tr],y[tr],x[va],seed=int(cp['seed']),feature_names=names)
            if pred.shape!=(len(va),2) or not np.isfinite(pred).all():raise ValueError('Invalid member OOF')
            out[va,j]=pred[:,1]
            traces.append(dict(crossfit_fold=k,member=j,fit_rows=len(tr),heldout_rows=len(va),
                fit_global_idx_sha256=digest_array(np.asarray(fit_idx)[tr]),heldout_global_idx_sha256=digest_array(np.asarray(fit_idx)[va]),
                training_arrays_sha256=meta.get('training_data_sha256'),selected_epochs=meta.get('selected_epochs'),
                own_inner_selected_epochs=meta.get('inner',{}).get('selected_epochs'),
                teacher_seed=int(cp['seed']),teacher_recipe_sha256=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest(),
                source_sha256=hashlib.sha256(source.encode()).hexdigest(),heldout_labels_not_passed=True))
        seen[va]+=1
    if not np.all(seen==1):raise ValueError('OOF row coverage not exactly once')
    return out,traces

class BoundExperts:
    def __init__(self,c,x,qx,names,seed):
        entries=c['warm_entries'];_validate_scope(c,entries,len(x),len(qx))
        self.names=list(names);self.seed=seed;self.checkpoints=[];self.sources=[]
        for e in entries:
            _verified(e,'checkpoint');self.checkpoints.append(torch.load(e['checkpoint_path'],map_location='cpu',weights_only=True))
            self.sources.append(_verified(e,'source').decode('utf-8-sig'))
        self.construct()
    def construct(self):
        self.net=JointNetwork(self.checkpoints,self.sources,self.names,np.ones(len(self.checkpoints)),self.seed,True).eval()
        for p in self.net.parameters():p.requires_grad_(False)
    def values(self,x):
        self.net.eval()
        with torch.no_grad():return self.net.values(self.net.inputs(x)).numpy().astype(float)
    def export(self):return {k:v for k,v in self.__dict__.items() if k!='net'}
    @classmethod
    def restore(cls,s):
        o=cls.__new__(cls);o.__dict__.update(s);o.construct();return o

class DisagreementGate(nn.Module):
    def __init__(self,din,members,width):
        super().__init__();self.context=nn.Sequential(nn.Linear(din,width),nn.Tanh(),nn.Linear(width,members))
        nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)
        self.global_weights=nn.Parameter(torch.zeros(members))
    def forward(self,z,d,global_only=False):
        weights=self.global_weights[None].expand(len(z),-1) if global_only else self.context(z)
        return (weights.double()*d.double()).sum(1)/np.sqrt(d.shape[1])

class RoutingModel:
    def __init__(self,c,prep,columns,experts,gate,scale,context_epoch=0,global_epoch=0):
        self.config=c;self.prep=prep;self.columns=columns;self.experts=experts;self.gate=gate;self.scale=scale
        self.context_epoch=context_epoch;self.global_epoch=global_epoch
    def z(self,x):return self.prep.transform(x)[:,self.columns].copy()
    def predict_route(self,x,parent,global_only=False):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Matching finite parent required')
        out=np.asarray(parent,float).copy();epoch=self.global_epoch if global_only else self.context_epoch
        if epoch==0:return out
        self.gate.eval();values=self.experts.values(x);d=(values-values.mean(1,keepdims=True))/self.scale
        with torch.no_grad():delta=self.gate(torch.from_numpy(self.z(x)),torch.tensor(d,dtype=torch.float64),global_only).numpy()*self.scale
        out[:,1]=(out[:,1]+delta).clip(1e-3);return out
    def predict(self,x,parent=None):return self.predict_route(x,parent,False)
    def predict_control(self,x,parent=None):return self.predict_route(x,parent,True)
    def save(self,path):
        torch.save(dict(config=self.config,prep=self.prep.__dict__,columns=self.columns,experts=self.experts.export(),state=self.gate.state_dict(),scale=self.scale,
            context_epoch=self.context_epoch,global_epoch=self.global_epoch),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False);prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep']);e=BoundExperts.restore(v['experts'])
        gate=DisagreementGate(len(v['columns']),len(e.checkpoints),v['config']['gate_width']);gate.load_state_dict(v['state'])
        return cls(v['config'],prep,v['columns'],e,gate,v['scale'],v['context_epoch'],v['global_epoch'])

def routing_objective(gate,z,d,parent,truth,scale,global_only):
    p=(parent+scale*gate(z,d,global_only)).clamp_min(1e-3)
    return (p-truth).abs().mean()/scale

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Internal selection OR fixed refit')
    if set(config)-set(DEFAULTS)-{'warm_entries','fit_idx','query_idx'}:raise ValueError('Unknown scope/mechanism')
    c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    if c['crossfit_folds']!=3 or not 0<=c['max_epochs']<=160 or not 1<=c['patience']<=40 or c['gate_width']!=16:raise ValueError('Fixed structural budgets')
    if c['lr']!=.003 or c['weight_decay']!=.001 or c['batch_size']!=128:raise ValueError('Fixed optimization recipe')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if x.shape!=(len(x),22) or y.shape!=(len(x),2) or parent.shape!=y.shape or query_x.shape!=(len(query_x),22) or query_parent.shape!=(len(query_x),2):raise ValueError('Wrong scope')
    if not all(np.isfinite(v).all() for v in (x,y,parent,query_x,query_parent)) or (y<=0).any():raise ValueError('Finite positive data required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Wrong inner labels')
    e=BoundExperts(config,x,query_x,names,seed);oof,trace=crossfit_members(x,y,names,e.checkpoints,e.sources,config['fit_idx'],seed,callback)
    prep=Preprocessor(x,names,0);columns=[i for i,j in enumerate(prep.num_indices) if names[j] in TIME_FIELDS]+list(range(21,prep.output_dim))
    torch.manual_seed(seed);gate=DisagreementGate(len(columns),len(e.checkpoints),c['gate_width'])
    scale=max(float((y[:,1]-parent[:,1]).std()),1e-3);m=RoutingModel(c,prep,columns,e,gate,scale)
    z=torch.from_numpy(m.z(x));d=torch.tensor((oof-oof.mean(1,keepdims=True))/scale,dtype=torch.float64)
    pt=torch.tensor(parent[:,1],dtype=torch.float64);truth=torch.tensor(y[:,1],dtype=torch.float64)
    # Query functions serve only for internal epoch selection/inference.
    qv=e.values(query_x);qd=torch.tensor((qv-qv.mean(1,keepdims=True))/scale,dtype=torch.float64);qz=torch.from_numpy(m.z(query_x));qp=torch.tensor(query_parent[:,1],dtype=torch.float64)
    opt=torch.optim.AdamW(gate.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);rng=np.random.default_rng(seed)
    maximum=c['max_epochs'] if selected_settings is None else max(int(selected_settings['epochs']),int(selected_settings['global_control_epochs']))
    if not 0<=maximum<=160:raise ValueError('Refit epoch cap')
    best=[float(abs(query_parent[:,1]-selection_y[:,1]).mean())]*2 if selection_y is not None else [float('inf')]*2
    saved=[copy.deepcopy(gate.context.state_dict()),gate.global_weights.detach().clone()];chosen=[0,0];stale=[0,0]
    curves=[dict(epoch=0,OOF_teacher_rebuilds=trace,OOF_member_coverage_once=True,
        train_OOF_member_disagreement_std=float((oof-oof.mean(1,keepdims=True)).std()),fit_target_MAE=float(abs(parent[:,1]-y[:,1]).mean()),
        inner_parent_identity_MAE=best[0] if selection_y is not None else None,
        fit_only_preprocessor=True,member_infit_labels_not_used_for_routing_features=True)]
    for epoch in range(1,maximum+1):
        if callback:callback()
        gate.train()
        for ids in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/c['batch_size'])))):
            opt.zero_grad(set_to_none=True);loss=0.
            for j in [0,1]:
                bound=c['max_epochs'] if selected_settings is None else int(selected_settings['epochs'] if j==0 else selected_settings['global_control_epochs'])
                if epoch<=bound:loss=loss+routing_objective(gate,z[ids],d[ids],pt[ids],truth[ids],scale,bool(j))
            if not isinstance(loss,torch.Tensor):continue
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite routing loss')
            loss.backward();nn.utils.clip_grad_norm_(gate.context.parameters(),5);nn.utils.clip_grad_norm_([gate.global_weights],5);opt.step()
        gate.eval();row=dict(epoch=epoch)
        with torch.no_grad():
            for j in [0,1]:
                pred=(pt+scale*gate(z,d,bool(j))).clamp_min(1e-3);row['OOF_feature_fit_MAE_'+str(j)]=float((pred-truth).abs().mean())
                if selection_y is not None:
                    pred=(qp+scale*gate(qz,qd,bool(j))).clamp_min(1e-3).numpy();err=float(abs(pred-selection_y[:,1]).mean());row['selection_target_MAE_'+str(j)]=err
                    if err<best[j]-1e-10:
                        best[j]=err;chosen[j]=epoch;stale[j]=0
                        saved[j]=copy.deepcopy(gate.context.state_dict()) if j==0 else gate.global_weights.detach().clone()
                    else:stale[j]+=1
            weights=gate.context(z);row.update(context_weight_variation=float(weights.std(0,unbiased=False).mean()),context_weight_absmean=float(weights.abs().mean()),global_weight_absmean=float(gate.global_weights.abs().mean()))
        curves.append(row)
        if selection_y is not None and min(stale)>=c['patience']:break
    if selection_y is not None:
        gate.context.load_state_dict(saved[0]);gate.global_weights.data.copy_(saved[1]);m.context_epoch=chosen[0];m.global_epoch=chosen[1]
    else:m.context_epoch=int(selected_settings['epochs']);m.global_epoch=int(selected_settings['global_control_epochs'])
    settings={**c,'epochs':m.context_epoch,'global_control_epochs':m.global_epoch,'parent_identity_epoch0':True,
        'routing_fit_member_values_are_crossfit':True,'heldout_teacher_labels_excluded_from_training_and_stop':True,
        'warm_experts':len(e.checkpoints),'not_full19_W07':True,'official_scores_used':False,'outer_labels_used':False,
        'no_PC_or_full_Dream_RSI_RRSI_claim':True,'control_epoch_only_internal':True}
    return dict(model=m,prediction=m.predict(query_x,query_parent),train_prediction=m.predict(x,parent),selected_settings=settings,curves=curves)
