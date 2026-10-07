"""V2 signed intermediate components, positive final output; same exact LAD.

Actual loader only accepts complete frozen branch manifests. This file never
trains teachers. Stage0/1 are selected on innerB after numerical convergence.
"""
import sys
sys.dont_write_bytecode=True
import hashlib,json,pathlib
import numpy as np
import torch
import parent_tangent as pt
from stage_binding import Baseline,ih,sha
from exact_lad import solve_lad
from teacher_adapter import HERE,STORE,DATA,storage_binding,stage_binding,read

ARMS=('zero','own','joint')
RANK=32
DIRECTION_SEED=261003
_GEOMETRY_CACHE={}

def geometry(worlds,x,need_raw,callback=None):
    """Process-local immutable teacher geometry cache; never caches labels/beta."""
    x=np.asarray(x,dtype=float)
    key=hashlib.sha256(x.tobytes()+json.dumps([(w.binding['identity'],[(e['sha256'],e['source_sha256'],e['coefficient']) for e in w.binding['entries']]) for w in worlds],sort_keys=True).encode()).hexdigest()
    if key not in _GEOMETRY_CACHE:
        _GEOMETRY_CACHE[key]=dict(anchor=np.column_stack([v.anchor(x)[1] for v in worlds]))
    cached=_GEOMETRY_CACHE[key]
    if need_raw and 'raw' not in cached:cached['raw']=np.stack([v.raw_features(x,callback=callback) for v in worlds],axis=1)
    return cached['anchor'],cached.get('raw')

def validate_scope(config,w,x,query_x):
    current=config['fit_idx'];query=config['query_idx']
    A=w['teacher_fit_idx'];C=w['correction_calibration_idx']
    if len(set(current))!=len(current) or len(set(query))!=len(query) or set(current)&set(query):raise ValueError('current/query')
    if len(x)!=len(current) or len(query_x)!=len(query) or set(A)|set(C)!=set(current) or set(A)&set(C):raise ValueError('A/C current')
    if ih(current)!=w['current_fit_hash'] or ih(query)!=w['current_query_hash']:raise ValueError('stage binding identity')
    if w['teacher_fit_hash']!=ih(A) or w['calibration_fit_hash']!=ih(A) or w['teacher_hold_idx']!=C:raise ValueError('common teacher exclusion')

def load_stage_worlds(config,x,query_x,names):
    candidates=[stage_binding(s,f) for f in ('dev0','dev1') for s in ('selection','refit')]
    found=[v for v in candidates if v['current_fit_hash']==ih(config['fit_idx'])]
    if len(found)!=1:raise ValueError('current fit has no unique bound stage')
    w=found[0];validate_scope(config,w,x,query_x)
    audit=read(HERE/'INPUT_BINDINGS.json')
    for item in audit['files']:
        if sha(item['path'])!=item['sha256']:raise ValueError('audited input dependency changed')
    storage_binding()
    manifest_path=STORE/'teachers'/w['fold']/w['stage']/'STAGE_MANIFEST.json'
    manifest=read(manifest_path)
    if manifest['status']!='COMPLETE_SAME_A_THREE_TIME_BRANCHES' or manifest['teacher_fit_hash']!=ih(w['teacher_fit_idx']) or manifest['teacher_hold_hash']!=ih(w['correction_calibration_idx']):raise ValueError('complete common-exclusion manifest')
    lookup={r:i for i,r in enumerate(config['fit_idx'])};A=np.asarray(x)[[lookup[r] for r in w['teacher_fit_idx']]]
    worlds=[]
    for branch in range(3):
        binding={**w,'entries':[]};checkpoints=[];sources=[]
        for ordinal,entry in enumerate(w['entries']):
            record=manifest['branches'][branch]['members'][ordinal]
            if record['ordinal']!=ordinal or record['actual_seed']!=entry['member']['seed']+branch*100000:raise ValueError('fixed branch seed/member')
            for p,h in [('checkpoint_path','checkpoint_sha256'),('source_path','source_sha256')]:
                if sha(record[p])!=record[h]:raise ValueError('branch frozen artifact')
            ck=torch.load(record['checkpoint_path'],map_location='cpu',weights_only=True)
            old=torch.load(entry['path'],map_location='cpu',weights_only=True)
            if ck['recipe']!=old['recipe'] or ck['seed']!=record['actual_seed']:raise ValueError('branch seed/recipe')
            raw=A[:,[names.index(n) for n in ck['recipe']['input_features']]]
            if not np.allclose(ck['center'],raw.mean(0),rtol=1e-10,atol=1e-8) or not np.allclose(ck['scale'],np.where(raw.std(0)>1e-8,raw.std(0),1),rtol=1e-10,atol=1e-8):raise ValueError('branch A-only preprocessing')
            source=pathlib.Path(record['source_path']).read_text('utf-8-sig')
            new={**entry,'path':record['checkpoint_path'],'sha256':record['checkpoint_sha256'],'source':record['source_path'],'source_sha256':record['source_sha256'],
                 'serialized_source_sha256':hashlib.sha256(source.encode()).hexdigest(),'member':{**entry['member'],'seed':record['actual_seed']}}
            binding['entries'].append(new);checkpoints.append(ck);sources.append(source)
        worlds.append(pt.ParentTangentModel(dict(arm='head'),names,binding,checkpoints,sources,np.array([e['coefficient'] for e in w['entries']])))
    return w,worlds

def solve_control(anchor,raw,truth,arm,callback=None):
    """C-only RMS and mean. Never uses query inputs/labels to fit."""
    anchor=np.asarray(anchor,float);raw=np.asarray(raw,float);truth=np.asarray(truth,float)
    if anchor.shape!=(len(truth),3) or raw.shape!=(len(truth),3,32) or (truth<=0).any():raise ValueError('common C shapes')
    mean=float(truth.mean());rms=np.sqrt(np.mean(raw*raw,axis=0));rms=np.where(rms>1e-12,rms,1.)
    phi=raw/rms;beta=np.zeros((3,32));certificates=[]
    if arm=='joint':
        solution,certificate=solve_lad((phi/3).reshape(len(truth),96),(truth-anchor.mean(1))/mean,callback,lambda_l2=.002)
        beta=solution.reshape(3,32);certificates=[certificate]
    elif arm=='own':
        for branch in range(3):
            beta[branch],certificate=solve_lad(phi[:,branch],(truth-anchor[:,branch])/mean,callback,lambda_l2=.006)
            certificates.append(certificate)
    elif arm!='zero':raise ValueError('arm')
    branch_pred=anchor+mean*np.einsum('nwr,wr->nw',phi,beta)
    if not np.isfinite(branch_pred).all() or (branch_pred.mean(1)<=0).any():raise FloatingPointError('invalid final C serving')
    risk=float(abs(branch_pred.mean(1)-truth).sum()/truth.sum())
    own_risk=float(abs(branch_pred-truth[:,None]).sum()/3/truth.sum())
    penalty=float(.003/3*np.sum(beta*beta))
    return dict(beta=beta,rms=rms,mean_time=mean,certificates=certificates,final_C_WMAPE=risk,own_C_mean_WMAPE=own_risk,penalty=penalty,
                optimized_objective=(own_risk if arm=='own' else risk)+penalty)


def signed_component_time(world,anchor,raw):
    # Exact original pt.prediction_from arithmetic order; intermediate output
    # is a signed expansion component, not a standalone physical prediction.
    return np.asarray(anchor)+world.mean_time*(raw/world.rms)@world.beta

def checked_final(iron,components):
    components=np.asarray(components)
    if components.ndim!=2 or components.shape[0]!=3 or not np.isfinite(components).all():raise FloatingPointError('invalid signed components')
    prediction=np.column_stack([iron,components.mean(0)])
    if not np.isfinite(prediction).all() or (prediction<=0).any():raise FloatingPointError('nonpositive/nonfinite final serving')
    return prediction

class ServiceModel:
    def __init__(self,arm,names,reference_binding,worlds):
        if arm not in ARMS or len(worlds)!=3:raise ValueError('arm/branches')
        self.arm=arm;self.names=names;self.reference_binding=reference_binding;self.worlds=worlds
        self.reference=Baseline(reference_binding,names)
    def predict(self,x,parent=None):
        iron,_=self.reference.predict(x)
        need=any(np.any(w.beta) for w in self.worlds)
        anchors,raw=geometry(self.worlds,x,need)
        branches=[signed_component_time(w,anchors[:,i],raw[:,i] if need else np.zeros((len(x),32))) for i,w in enumerate(self.worlds)]
        return checked_final(iron,np.asarray(branches))
    def zero_prediction(self,x):
        iron,_=self.reference.predict(x)
        anchors,_=geometry(self.worlds,x,False)
        return checked_final(iron,anchors.T)
    def save(self,path):
        storage_binding()
        target=pathlib.Path(path).resolve();allowed=(STORE.resolve(),(DATA.parent/'artifacts').resolve())
        if not any(root in target.parents for root in allowed):raise ValueError('model output outside approved newroot storage/artifacts')
        torch.save(dict(format='common_excluded_signed_components_head96_v2',arm=self.arm,names=self.names,reference_binding=self.reference_binding,
            worlds=[dict(config=w.config,names=w.names,binding=w.binding,checkpoints=w.checkpoints,sources=w.sources,coefficients=w.coefficients,rms=w.rms,beta=w.beta,mean_time=w.mean_time) for w in self.worlds]),path)
    @classmethod
    def load(cls,path):
        d=torch.load(path,map_location='cpu',weights_only=False)
        if d.pop('format')!='common_excluded_signed_components_head96_v2':raise ValueError('model format')
        d['worlds']=[pt.ParentTangentModel(**v) for v in d['worlds']]
        return cls(**d)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('selection XOR refit')
    arm=config['arm'];x=np.asarray(x,float);y=np.asarray(y,float);query_x=np.asarray(query_x,float)
    if arm not in ARMS or y.shape!=(len(x),2):raise ValueError('arm/target')
    # Contract uses current-fit rows only. Teacher fitting itself saw A only.
    w,worlds=load_stage_worlds(config,x,query_x,names)
    ref=read(HERE/'REFERENCE_BINDINGS.json')[ih(config['fit_idx'])]
    lookup={r:i for i,r in enumerate(config['fit_idx'])};loc=[lookup[r] for r in w['correction_calibration_idx']]
    Cx=x[loc];truth=y[loc,1]
    anchor,raw=geometry(worlds,Cx,arm!='zero',callback)
    if arm=='zero':raw=np.zeros((len(loc),3,32))
    fitted=solve_control(anchor,raw,truth,arm,callback)
    for branch,v in enumerate(worlds):v.rms=fitted['rms'][branch];v.beta=fitted['beta'][branch];v.mean_time=fitted['mean_time']
    physical_C=np.column_stack([signed_component_time(v,anchor[:,i],raw[:,i]) for i,v in enumerate(worlds)])
    if not np.isfinite(physical_C).all() or (physical_C.mean(1)<=0).any():raise FloatingPointError('invalid physical final C serving')
    fitted['signed_C_component_nonpositive_counts']=(physical_C<=0).sum(0).tolist()
    fitted['signed_C_component_minima']=physical_C.min(0).tolist()
    fitted['physical_final_C_minimum']=float(physical_C.mean(1).min())
    physical_risk=float(abs(physical_C.mean(1)-truth).sum()/truth.sum())
    if abs(physical_risk-fitted['final_C_WMAPE'])>1e-12:raise ValueError('solved C risk differs from actual serving graph')
    fitted['actual_physical_serving_C_WMAPE']=physical_risk
    fitted['actual_vs_solved_C_risk_abs_error']=abs(physical_risk-fitted['final_C_WMAPE'])
    model=ServiceModel(arm,list(names),ref,worlds)
    zero=model.zero_prediction(query_x);corrected=model.predict(query_x)
    if selection_y is not None:
        labels=np.asarray(selection_y,float)
        if labels.shape!=corrected.shape or not np.isfinite(labels).all() or (labels<=0).any():raise ValueError('innerB labels')
        zero_mae=float(abs(zero[:,1]-labels[:,1]).mean());fitted_mae=float(abs(corrected[:,1]-labels[:,1]).mean())
        chosen=int(arm!='zero' and fitted_mae<zero_mae-1e-8)
    else:
        if selected_settings['arm']!=arm or selected_settings['direction_seed']!=DIRECTION_SEED or selected_settings['joint_lambda_l2']!=.002 or selected_settings['own_lambda_l2']!=.006:raise ValueError('fixed refit settings')
        chosen=selected_settings['stage'];zero_mae=None;fitted_mae=None
        if chosen not in (0,1) or (arm=='zero' and chosen):raise ValueError('stage0/1')
    if chosen==0:
        for v in worlds:v.beta=np.zeros(32)
    settings=dict(arm=arm,stage=chosen,rank_per_branch=32,direction_seed=DIRECTION_SEED,joint_lambda_l2=.002,own_lambda_l2=.006,teacher_boundary='same_A_three_Time_branches_shared_fixedbaseline')
    return dict(model=model,prediction=model.predict(query_x),train_prediction=model.predict(x),selected_settings=settings,
        curves=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in fitted.items()}],diagnostics=dict(common_C_excluded_by_all3=True,final_average_loss_used=arm=='joint',outer_targets_used=False,
        ownloss_not_gain=True,teacher_size_changed=True,shared_Aonly_fixed_baseline=True,independent_Time_branches=3,independent_full_baseline_groups=False,
        signed_components=True,positive_final_output_only=True,calibration_rows=len(loc),selection_zero_MAE=zero_mae,selection_corrected_MAE=fitted_mae,benefit_established=False))
