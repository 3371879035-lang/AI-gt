"""Approve own-FIT neural capsules, then freeze warm structural experiments."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
import pandas as pd
from common import ROOT,read,write,sha

SOURCE=ROOT/'function_preserving_v12'
OLD=ROOT/'tensor_origin_v7'
DEST=ROOT/'function_origin_v12'
if DEST.exists():raise FileExistsError('Never initialize a phase twice')
gate=read(SOURCE/'READY.json')
if not gate['root_independent_checks']['passed'] or gate['root_independent_checks']['tests']<14:
    raise ValueError('Actual independent source checks required')
for name,digest in gate['sources'].items():
    if sha(SOURCE/name)!=digest:raise ValueError('Changed checked source')
previous=read(ROOT/'local_linear_origin_v11/FEEDBACK_REVIEW.json')
if not previous['all_checks_passed'] or previous['completed_unique_jobs']!=44:raise ValueError('Actual prior feedback missing')
sys.path.insert(0,str(SOURCE))
spec=importlib.util.spec_from_file_location('checked_function_model',SOURCE/'model.py')
model=importlib.util.module_from_spec(spec);sys.modules[spec.name]=model;spec.loader.exec_module(model)
DEST.mkdir();(DEST/'data').mkdir()
for name in ('common.py','worker.py','launch.py','honest_model.py','publish.py'):
    shutil.copy2(OLD/name,DEST/name)
if sha(DEST/'honest_model.py')!=sha(SOURCE/'honest_model.py'):raise ValueError('Actual old controls changed')
shutil.copy2(SOURCE/'model.py',DEST/'warm_model.py');shutil.copy2(SOURCE/'METHOD.md',DEST/'METHOD.md')
(DEST/'test_warm.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import','from warm_model import'),encoding='utf8')
(DEST/'run_checks.py').write_text((OLD/'run_checks.py').read_text(encoding='utf8').replace("('test_tensor',)","('test_warm',)"),encoding='utf8')
(DEST/'router.py').write_text('''def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    else:
        from warm_model import create as factory
    return factory(config)
''',encoding='utf8')
worker=(OLD/'worker.py').read_text(encoding='utf8')
anchor="            model = create(job['config'])"
replacement=anchor+'''
            if job['config']['method']=='warm_t2':
                model.bind_context(job['context'],job['context_sha256'])
                if model.capsule['audit_binding']['data_sha256']!=job['data_sha256']:
                    raise ValueError('Own-FIT capsule and data differ')'''
if anchor not in worker:raise ValueError('Worker bind anchor missing')
worker=worker.replace(anchor,replacement)
(DEST/'worker.py').write_text(worker,encoding='utf8')

# Derive all arrays using only already approved own-FIT models and blind query
# features. Do not read bank y or any metric-only target file.
audit=read(ROOT/'T2_BASE_AUDIT.json')
canonical=Path(audit['canonical_source']['root'])
if sha(canonical/'runtime.py')!=audit['canonical_source']['source_files']['runtime.py']:
    raise ValueError('Canonical runtime changed')
manifest=read(canonical/'SOURCE_MANIFEST.json')
for name,digest in manifest.items():
    if sha(canonical/name)!=digest:raise ValueError('Canonical source changed')
rspec=importlib.util.spec_from_file_location('approved_warm_runtime',canonical/'runtime.py')
runtime=importlib.util.module_from_spec(rspec);sys.modules[rspec.name]=runtime;rspec.loader.exec_module(runtime)
_,_,dist=runtime.load_sources()
bank_path=Path(audit['canonical_bank']['path'])
if sha(bank_path)!=audit['canonical_bank']['sha256']:raise ValueError('Bank changed')
with np.load(bank_path,allow_pickle=False) as bank:
    bank_x=bank['X'];bank_ids=bank['ids'];names=bank['names']
if names.tolist()!=runtime.FEATURES:raise ValueError('Feature names differ')
plans=read(OLD/'DATA_MANIFEST.json')['plans'];aggregates=[]
for fold in ('dev0','dev1','dev2'):
    fold_audit=next(f for f in audit['matched_local_parents']['folds'] if f['fold']==fold)
    metadata_path=Path(fold_audit['npz_path']).parent/'metadata.json'
    if sha(metadata_path)!=fold_audit['metadata_sha256']:raise ValueError('Parent metadata changed')
    metadata=read(metadata_path)
    for stage,trace_name in [('inner','selection_valid'),('outer','outer_valid')]:
        trace=next(t for t in metadata['fit_trace'] if t['stage']==trace_name)
        evidence=next(t for t in fold_audit['traces'] if t['stage']==trace_name)
        path=Path(plans[fold][stage])
        if sha(path)!=plans[fold][stage+'_sha256']:raise ValueError('Existing lawful input changed')
        arrays=dict(np.load(path,allow_pickle=False))
        expected={'fit_x','fit_y','fit_ids','query_x','query_ids'}|({'selection_y','parent_prediction'} if stage=='inner' else set())
        if set(arrays)!=expected:raise ValueError('Unexpected blind input fields')
        tr,qu=np.asarray(trace['fit_idx'],int),np.asarray(trace['eval_idx'],int)
        if not np.array_equal(bank_ids[tr],arrays['fit_ids']) or not np.array_equal(bank_ids[qu],arrays['query_ids']):
            raise ValueError('Parent FIT/query true IDs differ')
        if not np.array_equal(bank_x[tr],arrays['fit_x'][:,:22]) or not np.array_equal(bank_x[qu],arrays['query_x'][:,:22]) or set(tr)&set(qu):
            raise ValueError('Parent official fields/exclusions differ')
        model_dir=Path(evidence['models_dir']);fit_json=model_dir.parent/'FIT.json'
        if sha(fit_json)!=evidence['fit_json_sha256'] or sha(model_dir/'ARTIFACT_MANIFEST.json')!=evidence['models_manifest_sha256']:
            raise ValueError('Own-FIT checkpoint provenance changed')
        fit_metadata=read(fit_json)
        if fit_metadata['identity']!=trace['detail']['identity'] or fit_metadata['train_rows']!=len(tr) or not fit_metadata['fit_labels_only'] or fit_metadata['query_target_fields'] or fit_metadata['fitted_full_data_model_loaded']:
            raise ValueError('Wrong trained parent range')
        runtime.verify_models(model_dir)
        expert_names=[f'expert_{seed}.pt' for seed in runtime.SEEDS]+['upstream_expert_260927.pt']
        experts=[torch.load(model_dir/name,map_location='cpu',weights_only=True) for name in expert_names]
        warm_inputs={};diffs=[]
        for part in ('fit','query'):
            raw=arrays[part+'_x'][:,:22];frame=pd.DataFrame(raw,columns=names.tolist());frame.insert(0,'sample_id',arrays[part+'_ids'])
            parent,parts=runtime.predict_frame(frame,models=model_dir,return_parts=True)
            upstream=runtime.expert_predict(model_dir/'upstream_expert_260927.pt',frame,dist).astype(np.float64)
            unrounded=.5*parts['mdv2_time']+.25*upstream+.25*parts['expert_times'][1]
            if part=='query':
                if not np.array_equal(parent[:,1],arrays['query_x'][:,23]):raise ValueError('Actual full T2 Time control differs')
                if np.max(np.abs(parent[:,0]-arrays['query_x'][:,22]))>1e-8:raise ValueError('Original Iron reproduction tolerance exceeded')
                # Preserve the original Iron bits and Time exactly on queries.
                parent=arrays['query_x'][:,22:24].copy()
            warm_inputs[part+'_x']=np.column_stack((raw,parent,unrounded))
            reference=np.column_stack((parts['expert_times'].T,upstream))
            ours=[]
            for checkpoint in experts:
                net=model.FieldExpert(checkpoint,'continue');encoded=net.encode(raw)
                with torch.no_grad():pred=np.concatenate([net(encoded[j:j+256]).numpy() for j in range(0,len(raw),256)])
                ours.append(pred)
            ours=np.column_stack(ours)
            if not np.array_equal(ours,reference):raise ValueError('Actual 7 expert forwards are not exact')
            diffs.append(float(np.max(np.abs(ours-reference))))
        warm_arrays={**arrays,**warm_inputs}
        target_path=DEST/'data'/f'{fold}_{stage}_blind.npz'
        np.savez_compressed(target_path,**warm_arrays)
        capsule=dict(experts=experts,parent_identity=fit_metadata['identity'],audit_binding=dict(
             query_truth_present=False,query_rows_excluded_from_parent_FIT=True,
             data_sha256=sha(target_path),parent_fit_manifest_sha256=sha(fit_json),
             model_manifest_sha256=sha(model_dir/'ARTIFACT_MANIFEST.json')))
        capsule_path=DEST/'data'/f'{fold}_{stage}_experts.pt';torch.save(capsule,capsule_path)
        plans[fold]['warm_'+stage]=str(target_path);plans[fold]['warm_'+stage+'_sha256']=sha(target_path)
        plans[fold][stage+'_context']=str(capsule_path);plans[fold][stage+'_context_sha256']=sha(capsule_path)
        # Real new topologies must retain each actual parent's learned function.
        starting=[]
        for kind in ('expand','hidden_block'):
            net=model.create(dict(kind=kind,method='warm_t2',max_steps=0));net.bind_capsule(capsule)
            net.fit(warm_arrays['fit_x'],warm_arrays['fit_y'],fixed=0,seed=20261002)
            if not np.array_equal(net.predict(warm_arrays['query_x']),arrays['query_x'][:,22:24]):raise ValueError('Starting complete T2 formula differs')
            starting.append(dict(kind=kind,starting_neural_functions_exact=True,complete_T2_query_pair_exact=True))
        aggregates.append(dict(fold=fold,stage=stage,fit_rows=len(tr),query_rows=len(qu),
             parent_identity=fit_metadata['identity'],checkpoint_manifest_sha256=evidence['models_manifest_sha256'],
             lawful_parent_FIT_query_IDs_exact=True,all_seven_actual_expert_functions_exact=True,
             maximum_expert_forward_drift=max(diffs),starting_topologies=starting,
             FIT_parent_is_in_sample_not_OOF=True,query_truth_in_capsule=False,
             data_sha256=sha(target_path),capsule_sha256=sha(capsule_path)))
        print(f'{fold} {stage} lawful seven-expert functions and new starts exact',flush=True)
write(DEST/'CAPSULE_GATE.json',dict(passed=True,six_actual_parent_contexts=aggregates,
      source_primary=sha(canonical/'runtime.py'),no_bank_targets_read=True,query_truth_physically_absent_from_outer=True,
      capsules_private=True,original_T2_query_Time_exact=True))
write(DEST/'DATA_MANIFEST.json',dict(plans=plans))
grammar=[dict(id='T_actual_T2',method='t2_control',target_scope='both',max_steps=32),
         dict(id='T_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
         dict(id='T_magnitude_dual',method='honest_forest',target_scope='both',max_steps=32)]+model.recommended_configs()
for config in grammar:config['line']='function_preserving'
write(DEST/'GRAMMAR.json',grammar)
controller=(ROOT/'local_linear_origin_v11/controller.py').read_text(encoding='utf8')
changes={
"'llf_model.py'":"'warm_model.py'",
"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','L_time_mean','L_time_linear_L2','L_direct_L2']":"INITIAL=['T_actual_T2','T_magnitude_time','T_magnitude_dual','N_continue','N_field_expand']",
"mechanisms=('direct','residual','constant','linear','l2','smooth_l1','both')":"mechanisms=('continue','expand','hidden_block','forest','both')",
"'local_linear_forest'":"'function_preserving'",
"('L_direct_L2','L_time_mean','L_time_linear_L2','L_time_smooth','L_dual_smooth')":"('N_continue','N_field_expand','N_hidden_block')",
"initial_direct_origin_and_paired_constant_linear_controls_protected=True":"initial_same_start_continuation_and_field_expansion_protected=True",
}
for a,b in changes.items():
    if a not in controller:raise ValueError('Controller anchor missing: '+a)
    controller=controller.replace(a,b)
start=controller.index('def job(config,fold,stage,fixed=None):');end=controller.index('\n\ndef batch(',start)
controller=controller[:start]+'''def job(config,fold,stage,fixed=None):
    session=read(ROOT/'SESSION.json');plan=session['plans'][fold]
    jid=f'{stage}_{config["id"]}_{fold}'
    key=('warm_'+stage) if config['method']=='warm_t2' else stage
    result=dict(id=jid,config=config,fold=fold,stage=stage,fixed_steps=fixed,seed=session['seed'],
                sources=session['sources'],snapshot=session['snapshot'],data=plan[key],
                data_sha256=plan[key+'_sha256'],out=str(ROOT/'results'/jid))
    if config['method']=='warm_t2':
        result.update(context=plan[stage+'_context'],context_sha256=plan[stage+'_context_sha256'])
    return result
''' + controller[end:]
controller=controller.replace("        if sha(plan['outer'])!=plan['outer_sha256'] or result['data_sha256']!=plan['outer_sha256']:","        data_key='warm_outer' if choice['config']['method']=='warm_t2' else 'outer'\n        if sha(plan[data_key])!=plan[data_key+'_sha256'] or result['data_sha256']!=plan[data_key+'_sha256']:")
controller=controller.replace("data=dict(np.load(plan['outer'],allow_pickle=False));pred=", "data=dict(np.load(plan[data_key],allow_pickle=False));pred=")
# Capsules are checked before the metric-only truth is opened as well.
needle="        if not result['save_load_exact'] or not result['outer_query_labels_physically_absent']:"
controller=controller.replace(needle,"        if choice['config']['method']=='warm_t2' and sha(plan['outer_context'])!=plan['outer_context_sha256']:\n            raise ValueError('Frozen own-FIT capsule changed')\n"+needle)
(DEST/'controller.py').write_text(controller,encoding='utf8')
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'));write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
(DEST/'PROPOSAL.md').write_text((SOURCE/'METHOD.md').read_text(encoding='utf8')+'\n\nActual six same-FIT contexts and all42 expert functions passed independent forward checks; two transformed starts per context reproduce the complete original T2 query pair. Capsules and derived intermediate arrays are private. Strong forest controls continue to receive the identical old arrays. Three finite state mechanisms include a required continuation control; own-fold Bayesian feedback decides when to expose the hidden block after the first actual feedback. Exhaustion, not learned stop, ends this grammar.\n',encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
print(str(DEST))
