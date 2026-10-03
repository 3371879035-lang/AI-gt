"""Separate complete19 teacher-world tangents calibrated ONLY on excluded rows.

Current-fit teacher-world committee; changed teacher size is a joint boundary.
Not an independent scientific holdout or a claim of useful signal.
"""
import hashlib,json,pathlib,sys
sys.dont_write_bytecode=True # importing reviewed helpers must not write there
import numpy as np
import torch
HERE=pathlib.Path(__file__).resolve().parent
# Frozen snapshots copy reviewed helpers alongside this module. Development
# uses the existing sibling implementation without editing/copying its files.
IMPLEMENTATION=HERE if (HERE/'parent_tangent.py').is_file() else HERE.parent/'implementation'
sys.path.insert(0,str(IMPLEMENTATION))
import parent_tangent as pt
from lad_map import solve_lad
from stage_binding import Baseline,sha,ih

ARMS=('zero_world','body','head')

def validate_partitions(worlds,current_rows,query_rows):
    current=set(current_rows);query=set(query_rows)
    if len(current)!=len(current_rows) or len(query)!=len(query_rows) or current&query:
        raise ValueError('currentfit/query isolation')
    if len(worlds)!=3:raise ValueError('exactly3 worlds')
    coverage={r:0 for r in current}
    for w in worlds:
        teacher=w['teacher_fit_idx'];cal=w['correction_calibration_idx']
        if len(set(teacher))!=len(teacher) or len(set(cal))!=len(cal):raise ValueError('duplicate world rows')
        if set(teacher)&set(cal) or set(teacher)|set(cal)!=current or (set(teacher)|set(cal))&query:
            raise ValueError('world teacher/calibration/query isolation')
        if w['teacher_hold_idx']!=cal or w['fit_hash']!=ih(teacher) or w['teacher_fit_hash']!=ih(teacher):
            raise ValueError('actual teacher fit hash')
        if w['calibration_fit_hash']!=ih(teacher) or w['correction_calibration_hash']!=ih(cal):
            raise ValueError('original shift versus new correction calibration scope')
        if w['current_fit_hash']!=ih(current_rows):raise ValueError('currentfit binding')
        if w['query_hash']!=ih(cal) or w['current_query_hash']!=ih(query_rows):raise ValueError('teacher versus current query binding')
        for r in cal:coverage[r]+=1
    if set(coverage.values())!={1}:raise ValueError('held calibration coverage exactlyonce')

def load_world_stage(config,x,query_x,names):
    """Future real loader; never invoked by metadata audit or synthetic tests."""
    audit=json.loads((HERE/'AUDIT_REPORT.json').read_text(encoding='utf-8-sig'))
    path=HERE/'validated_world_bindings.json'
    if sha(path)!=audit['validated_bindings_sha256']:raise ValueError('verified world bindings changed')
    for file in audit['source_bindings']:
        if sha(file['path'])!=file['sha256']:raise ValueError('audited history source changed')
    helpers=json.loads((HERE/'HELPER_BINDINGS.json').read_text(encoding='utf-8-sig'))
    for filename,digest in helpers.items():
        if sha(IMPLEMENTATION/filename)!=digest:raise ValueError('reviewed helper changed')
    pt.verify_loader_binding()
    full,unused_ck,unused_sources,coefs=pt.load_stage(config,x,query_x,names)
    del unused_ck,unused_sources
    worlds=json.loads(path.read_text(encoding='utf-8-sig'))[ih(config['fit_idx'])]
    validate_partitions(worlds,config['fit_idx'],config['query_idx'])
    lookup={r:i for i,r in enumerate(config['fit_idx'])};payloads=[]
    for binding in worlds:
        provenance=binding['verified_provenance']
        for path_key,hash_key in [('parent_metadata_path','parent_metadata_sha256'),
            ('original_fit_metadata_path','original_fit_metadata_sha256'),('original_model_manifest_path','original_model_manifest_sha256')]:
            if sha(provenance[path_key])!=provenance[hash_key]:raise ValueError('teacher trace/cache metadata changed')
        for item in provenance['member_metadata']:
            if sha(item['path'])!=item['sha256']:raise ValueError('teacher member provenance changed')
        ck=[];sources=[];entries=[]
        for entry in binding['entries']:
            if sha(entry['path'])!=entry['sha256'] or sha(entry['source'])!=entry['source_sha256']:
                raise ValueError('teacher source/weights changed')
            z=torch.load(entry['path'],map_location='cpu',weights_only=True)
            member=entry['member']
            expected=binding['raw_recipe']['jobs'][member['rebuilt_job']]['recipe'] if 'rebuilt_job' in member else json.loads((pathlib.Path(binding['source'])/'source/product/recipe.json').read_text())
            if z['seed']!=member['seed'] or z['recipe']!=expected:raise ValueError('teacher checkpoint seed/recipe')
            cols=[names.index(n) for n in z['recipe']['input_features']]
            teacher_x=np.asarray(x)[[lookup[r] for r in binding['teacher_fit_idx']]][:,cols]
            expected_scale=np.where(teacher_x.std(0)>1e-8,teacher_x.std(0),1.)
            if not np.allclose(z['center'],teacher_x.mean(0),rtol=1e-10,atol=1e-8) or not np.allclose(z['scale'],expected_scale,rtol=1e-10,atol=1e-8):
                raise ValueError('teacher-fit preprocessing scope')
            source=pathlib.Path(entry['source']).read_text(encoding='utf-8-sig')
            entries.append({**entry,'serialized_source_sha256':hashlib.sha256(source.encode()).hexdigest()})
            ck.append(z);sources.append(source)
        binding={**binding,'entries':entries}
        payloads.append(dict(binding=binding,checkpoints=ck,sources=sources,coefficients=np.asarray(coefs)))
    return full,payloads

class HonestWorldModel:
    def __init__(self,arm,names,reference_binding,worlds):
        if arm not in ARMS or len(worlds)!=3:raise ValueError('arm/world count')
        self.arm=arm;self.names=list(names);self.reference_binding=reference_binding
        self.reference=Baseline(reference_binding,self.names)
        self.worlds=list(worlds)

    def predict(self,x,parent=None):
        iron,_=self.reference.predict(x)
        # Predict each actual original world+its own beta, average OUTPUTS.
        time=np.mean([world.predict(x)[:,1] for world in self.worlds],axis=0)
        prediction=np.column_stack([iron,time])
        if not np.isfinite(prediction).all() or (prediction<=0).any():raise FloatingPointError('world committee serving')
        return prediction

    def zero_prediction(self,x):
        iron,_=self.reference.predict(x)
        time=np.mean([world.anchor(x)[1] for world in self.worlds],axis=0)
        pred=np.column_stack([iron,time])
        if not np.isfinite(pred).all() or (pred<=0).any():raise FloatingPointError('zero committee')
        return pred

    def save(self,path):
        payloads=[]
        for w in self.worlds:
            payloads.append(dict(config=w.config,names=w.names,binding=w.binding,checkpoints=w.checkpoints,
                sources=w.sources,coefficients=w.coefficients,rms=w.rms,beta=w.beta,mean_time=w.mean_time))
        torch.save(dict(format='honest_teacher_world_jvp_v1',rank=32,direction_seed=pt.DIRECTION_SEED,
            arm=self.arm,names=self.names,reference_binding=self.reference_binding,worlds=payloads),path)

    @classmethod
    def load(cls,path):
        state=torch.load(path,map_location='cpu',weights_only=False)
        if state['format']!='honest_teacher_world_jvp_v1' or state['rank']!=32 or state['direction_seed']!=pt.DIRECTION_SEED:
            raise ValueError('honest world format')
        worlds=[pt.ParentTangentModel(**p) for p in state['worlds']]
        return cls(state['arm'],state['names'],state['reference_binding'],worlds)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('selection XOR refit')
    arm=config['arm']
    if arm not in ARMS:raise ValueError('arm')
    for key,value in [('rank',32),('direction_seed',pt.DIRECTION_SEED),('lambda_l2',.003)]:
        if key in config and config[key]!=value:raise ValueError('fixed science setting')
    if selected_settings is not None:
        if any(selected_settings[key]!=value for key,value in [('arm',arm),('rank',32),('direction_seed',pt.DIRECTION_SEED),('lambda_l2',.003)]):
            raise ValueError('fixed refit setting')
        chosen=selected_settings['stage']
        if chosen not in (0,1) or (arm=='zero_world' and chosen!=0):raise ValueError('committee stage0/1 only')
    x=np.asarray(x,dtype=float);query_x=np.asarray(query_x,dtype=float);y=np.asarray(y,dtype=float)
    if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('fit target shape')
    reference,payloads=load_world_stage(config,x,query_x,names)
    validate_partitions([p['binding'] for p in payloads],config['fit_idx'],config['query_idx'])
    lookup={r:i for i,r in enumerate(config['fit_idx'])};worlds=[];curves=[]
    need_fit=arm!='zero_world' and (selected_settings is None or chosen==1)
    for payload in payloads:
        # No teacher-fit labels are indexed here. Those rows supplied source-
        # audited frozen teachers, and their excluded block alone calibrates beta.
        world=pt.ParentTangentModel(config=dict(arm='anchor' if arm=='zero_world' else arm),names=names,**payload)
        cal_idx=payload['binding']['correction_calibration_idx']
        loc=[lookup[r] for r in cal_idx]
        cal_x=x[loc];cal_time=y[loc,1]
        world.mean_time=float(cal_time.mean())
        _,anchor=world.anchor(cal_x)
        certificate=None;beta=np.zeros(32);unpenalized=None
        if need_fit:
            raw=world.raw_features(cal_x,callback=callback)
            world.rms=np.sqrt(np.mean(raw*raw,axis=0));world.rms=np.where(world.rms>1e-12,world.rms,1.)
            scaled=raw/world.rms;residual=(cal_time-anchor)/world.mean_time
            beta,certificate=solve_lad(scaled,residual,callback=callback)
            world.beta=beta
            # Fitted cal and query serving invalidity fails, never chooses zero.
            world.prediction_from(np.ones(len(cal_x)),anchor,raw)
            world.predict(query_x)
            unpenalized=float(np.mean(np.abs(residual-scaled@beta)))
        worlds.append(world)
        curves.append(dict(world=payload['binding']['world_ordinal'],teacher_fit_hash=payload['binding']['teacher_fit_hash'],
            correction_calibration_hash=payload['binding']['correction_calibration_hash'],calibration_rows=len(loc),
            calibration_mean_Time=world.mean_time,calibration_rms=world.rms.tolist(),solver_certificate=certificate,
            zero_calibration_Time_MAE=float(np.mean(np.abs(cal_time-anchor))),
            fitted_calibration_Time_MAE=None if unpenalized is None else unpenalized*world.mean_time,
            fitted_calibration_Time_WMAPE=unpenalized,beta_l2=float(np.linalg.norm(beta))))
    committee=HonestWorldModel(arm,names,reference,worlds)
    zero=committee.zero_prediction(query_x);fitted=committee.predict(query_x)
    comparison=None
    if selection_y is not None:
        labels=np.asarray(selection_y,dtype=float)
        if labels.shape!=(len(query_x),2) or not np.isfinite(labels).all() or (labels<=0).any():raise ValueError('selection labels')
        zero_mae=float(np.mean(np.abs(labels[:,1]-zero[:,1])))
        fitted_mae=float(np.mean(np.abs(labels[:,1]-fitted[:,1])))
        chosen=int(need_fit and fitted_mae<zero_mae-1e-8)
        comparison=dict(zero_committee_Time_MAE=zero_mae,all3_converged_calibrated_Time_MAE=fitted_mae)
    if chosen==0:
        for world in committee.worlds:world.beta=np.zeros(32)
    settings=dict(arm=arm,stage=int(chosen),rank=32,direction_seed=pt.DIRECTION_SEED,lambda_l2=.003,outer_labels_used=False)
    return dict(model=committee,prediction=committee.predict(query_x),train_prediction=committee.predict(x),selected_settings=settings,
        curves=curves,diagnostics=dict(separate_world_beta=True,parameter_coordinates_mixed=False,teacher_labels_exclude_own_calibration=True,
            teacher_size_changed=True,teacher_size_self_inclusion_not_separately_identified=True,
            reference_Iron_fullcurrentfit=True,selection_comparison=comparison,
            current_fit_hash=ih(config['fit_idx']),query_hash=ih(config['query_idx']),parent_Time_used=False,
            honest_within_currentfit_teacher_calibration=True,independent_scientific_holdout=False))
