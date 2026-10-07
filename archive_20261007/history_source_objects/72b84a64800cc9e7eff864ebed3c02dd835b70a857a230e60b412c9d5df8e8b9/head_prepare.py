"""Prepare six unlabelled120 jobs and separate external inner metric routing."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,shutil,importlib.util
import numpy as np,torch
from head_common import read,save,sha,check,sources,packet,verify_cache,verify_runtime,ids_sha
HERE=Path(__file__).resolve().parent
SOURCE_FILES=('composed_risk_head.py','warm_channel_coupling_original.py','head_common.py','head_prepare.py','head_worker.py','head_metric.py','head_dispatcher.py','after_cache.py')
def load(path):
    s=importlib.util.spec_from_file_location('_head_v2_engineering',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def config(head,snap,origin,risk):
    return dict(coupling='bilinear',readout='direct',max_epochs=120,risk=risk,member_coefficient=head.MEMBER_COEFFICIENT,
        warm_checkpoint_path=origin['warm_checkpoint_path'],warm_checkpoint_sha256=origin['warm_checkpoint_sha256'],warm_source_path=str(snap/'distribution.py'),warm_source_sha256=sha(snap/'distribution.py'))
def engineering(head,cfg,fit,query,provenance):
    # Only own-FIT labels, query features, and query parent enter these calls.
    original_cfg={**cfg,'risk':head.ORIGINAL_RISK}
    old=head._original.fit_predict(original_cfg,fit['fit_x'],fit['fit_y'],fit['fit_parent'],query['query_x'],query['query_parent'],fit['names'].tolist(),261001,
        selected_settings=dict(epochs=2,coupling='bilinear',readout='direct'))
    reference=head.fit_train_unlabelled(original_cfg,fit['fit_x'],fit['fit_y'],fit['fit_parent'],query['query_x'],query['query_parent'],fit['names'].tolist(),261001,
        phase='engineering_two_epoch',fixed_epochs=2,fit_parent_provenance=provenance)
    for n,v in old['model'].coupling.state_dict().items():
        if not torch.equal(v,reference['model'].coupling.state_dict()[n]):raise ValueError('Actual source original two-epoch trajectory not exact')
    if not np.array_equal(old['prediction'],reference['prediction']):raise ValueError('Actual original short saved output not exact')
    risks=[]
    for risk in (head.SCALED_RISK,head.COMPOSED_RISK):
        r=head.fit_train_unlabelled({**cfg,'risk':risk},fit['fit_x'],fit['fit_y'],fit['fit_parent'],query['query_x'],query['query_parent'],fit['names'].tolist(),261001,
            phase='engineering_two_epoch',fixed_epochs=2,fit_parent_provenance=provenance)
        if r['immutable_reference_sha256']!=reference['immutable_reference_sha256'] or r['coupling_initialization_sha256']!=reference['coupling_initialization_sha256']:raise ValueError('Risk init/reference allocation mismatch')
        if not np.isfinite(r['prediction']).all() or not np.array_equal(r['prediction'][:,0],query['query_parent'][:,0]):raise ValueError('Short new risk output/Iron gate')
        risks.append(dict(risk=risk,checkpoint_epochs=r['checkpoint_epochs'],reference_exact=True,initialization_exact=True))
    return dict(short_original_trajectory_exact=True,new_risks=risks,query_truth_read=False,actual_two_epoch_calls=4,completed_original120_repeated=False)

def prepare(cache_session_path,output_root):
    cache_session_path=Path(cache_session_path).resolve();ready_path=cache_session_path.with_name('READY.json');completion=cache_session_path.with_name('COMPLETED.json')
    if not cache_session_path.exists() or not ready_path.exists() or not completion.exists():return dict(status='SOURCE_PREPARED_WAITING_COMPLETE_CACHE',jobs_prepared=0,no_head_launch=True,head_optimizer_started=False)
    root=Path(output_root).resolve();runtimepath=root/'HEAD_RUNTIME.json';metricpath=root/'METRIC_SESSION.json';dispatcherpath=root/'HEAD_SESSION.json'
    if runtimepath.exists():
        verify_runtime(runtimepath);return read(root/'HEAD_PREPARED.json')
    cache,ready,data_gate=verify_cache(cache_session_path);done=read(completion)
    if done['status']!='completed' or done['source_hashes']!=cache['sources'] or done['ready_sha256']!=sha(ready_path):raise ValueError('Final cache completion source gate')
    check(cache['inventory_path'],cache['inventory_sha256']);inv=read(cache['inventory_path'])
    matchedpath=cache_session_path.parent.parent/'matched_control/SESSION.json';check(matchedpath,inv['session_sha256']);matched=read(matchedpath);sources(matched)
    tiny=HERE/'SYNTHETIC_CHECKS.json';tg=read(tiny)
    if tg['official_rows_loaded'] is not False or tg.get('unlabelled_continuous_training_gate_passed') is not True or tg.get('strict_optimizer_RNG_resume_gate_passed') is not True:raise ValueError('Unlabelled continuous and strict optimizer/RNG resume tiny gates required')
    for n,h in tg['source_sha256'].items():check(HERE/n,h)
    cgpath=HERE/'CONTINUATION_SOURCE_CHECKS.json';cg=read(cgpath)
    if cg.get('worker_physical_truth_absence_source_gate') is not True or cg.get('source_checks_passed') is not True:raise ValueError('Physical worker/source continuation gate required')
    for n,h in cg['source_sha256'].items():check(HERE/n,h)
    snap=root/'snapshot'
    if snap.exists():raise ValueError('Preserve partial head snapshot; no overwriting')
    snap.mkdir(parents=True)
    for n in SOURCE_FILES:shutil.copyfile(HERE/n,snap/n)
    check(Path(matched['snapshot'])/'distribution.py',matched['warm_source_sha256']);shutil.copyfile(Path(matched['snapshot'])/'distribution.py',snap/'distribution.py')
    resource_source=Path(cache['snapshot'])/'resource_gate.py';check(resource_source,cache['sources']['resource_gate.py']);shutil.copyfile(resource_source,snap/'resource_gate.py')
    src={p.name:sha(p) for p in sorted(snap.iterdir()) if p.is_file()};head=load(snap/'composed_risk_head.py');torch.set_num_threads(1)
    origins=[];metricorigins=[];jobs=[];proofs=[];metriclabels={}
    for fold in ('dev0','dev1','dev2'):
        oldjobpath=matchedpath.parent/'jobs'/(fold+'_C063_seed261001_inner.json');oj=read(oldjobpath)
        if oj['stage']!='inner' or oj['fold']!=fold:raise ValueError('Only declared actual own-inner origin')
        # Do not hash the complete legacy context: it contains selection_y.
        # Only approved FIT/features/parent members are extracted below; the
        # external metric binds the full original archive after its blind gate.
        for stem in ('warm_checkpoint','warm_metadata'):check(oj[stem],oj[stem+'_sha256'])
        rp=Path(oj['out'])/'RESULT.json';result=read(rp)
        if result['status']!='completed' or result['job_sha256']!=sha(oldjobpath) or result['source_hashes']!=matched['sources']:raise ValueError('ActualC063 control source/recipe changed')
        for stem in ('model','prediction','curves'):check(result[stem+'_path'],result[stem+'_sha256'])
        # This extraction intentionally never accesses the old selection_y array.
        fields=('fit_x','fit_y','fit_ids','fit_idx','query_x','query_ids','names','query_parent')
        ctx=packet(oj['context'],fields,exact=False);wm=read(oj['warm_metadata'])
        # Bind extracted members to the already source-bound, label-blind raw
        # provider. Its query packet never contains selection/outer truth.
        raw=next(p for p in matched['plans'][fold]['raw_plans'] if p['role']=='selection_valid')
        check(raw['context'],raw['context_sha256'])
        approved_fields=('fit_x','fit_y','fit_ids','fit_idx','query_x','query_ids','names')
        approved=packet(raw['context'],approved_fields,exact=False)
        for name in approved_fields:
            if not np.array_equal(ctx[name],approved[name]):raise ValueError('Approved FIT/query feature member changed '+name)
        oldquery=packet(result['prediction_path'],('query_ids','prediction','parent'))
        if not np.array_equal(ctx['query_ids'],oldquery['query_ids']) or not np.array_equal(ctx['query_parent'],oldquery['parent']):raise ValueError('Actual same-FIT query parent or ID changed')
        if wm['source_sha256']!=matched['warm_source_sha256'] or wm['evaluation_labels_used'] is not False or not np.array_equal(np.asarray(wm['fit_idx']),ctx['fit_idx']):raise ValueError('Own-FIT warm role gate')
        if set(map(str,ctx['fit_ids']))&set(map(str,ctx['query_ids'])):raise ValueError('FIT/query overlap')
        mp=cache_session_path.parent/'assembled'/fold/'OOF_PARENT.json';meta=read(mp);parent=packet(meta['parent_path'],('fit_ids','fit_idx','parent'))
        prov=dict(metadata_path=str(mp),metadata_sha256=sha(mp),fit_ids=ctx['fit_ids'],fit_idx=ctx['fit_idx'],expected_sources=cache['sources']);head.validate_fit_parent(parent['parent'],ctx['fit_x'],prov)
        minimal=dict(fold=fold,warm_checkpoint_path=oj['warm_checkpoint'],warm_checkpoint_sha256=oj['warm_checkpoint_sha256'],warm_metadata_path=oj['warm_metadata'],warm_metadata_sha256=oj['warm_metadata_sha256'],parent_metadata_path=str(mp),parent_metadata_sha256=sha(mp))
        full=dict(minimal,job_path=str(oldjobpath),job_sha256=sha(oldjobpath),actual_control_RESULT_path=str(rp),actual_control_RESULT_sha256=sha(rp))
        for stem in ('model','prediction','curves'):full['actual_control_'+stem+'_path']=result[stem+'_path'];full['actual_control_'+stem+'_sha256']=result[stem+'_sha256']
        fit={k:ctx[k] for k in ('fit_x','fit_y','fit_ids','fit_idx','names')};fit['fit_parent']=parent['parent'];query={k:ctx[k] for k in ('query_x','query_ids','names','query_parent')}
        binds={}
        for role,value in (('optimizer',fit),('query',query)):
            fp=root/'contexts'/(fold+'_'+role+'.npz');fp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(fp,**value);binds[role]=dict(path=str(fp),sha256=sha(fp))
        p=engineering(head,config(head,snap,minimal,head.COMPOSED_RISK),fit,query,prov);p.update(fold=fold,approved_blind_raw_capsule_path=raw['context'],approved_blind_raw_capsule_sha256=raw['context_sha256'],approved_FIT_and_query_members_exact=True,actual_control_query_parent_exact=True);proofs.append(p);origins.append(minimal);metricorigins.append(full)
        # Only the external metric process opens/hashes this complete old label file after its artifact gate.
        metriclabels[fold]=dict(path=oj['context'],sha256=oj['context_sha256'],query_ids_sha256=ids_sha(ctx['query_ids']),label_fields=('query_ids','selection_y'),own_inner_only=True)
        for risk,short in ((head.SCALED_RISK,'scaled'),(head.COMPOSED_RISK,'strict_composed')):
            jid=fold+'_C063_'+short+'_seed261001_inner';jp=root/'jobs'/(jid+'.json');save(jp,dict(id=jid,kind='head',stage='inner_training',fold=fold,risk=risk,seed=261001,runtime_session_path=str(runtimepath),out=str(root/'artifacts'/jid),optimizer_capsule=binds['optimizer'],query_capsule=binds['query'],config=config(head,snap,minimal,risk),origin=minimal,query_truth_physically_absent=True));jobs.append(str(jp))
    gatepath=root/'ENGINEERING_GATE.json';save(gatepath,dict(schema='C063_head_physical_blind_engineering_v2',passed=True,folds=proofs,source_hashes=src,cache_session_sha256=sha(cache_session_path),query_truth_read=False,actual_two_epoch_calls=12,new_risk_calls=6,short_original_equivalence_calls=6,total_FIT_epochs=24,completed_control120_repeated=False))
    runtime=dict(schema='C063_unlabelled_head_runtime_v2',root=str(root),snapshot=str(snap),sources=src,python='D:/python/python.exe',jobs=jobs,job_count=6,job_sha256={p:sha(p) for p in jobs},no_query_targets_in_runtime=True,no_outer_jobs=True,completed_target_epochs=120,
        cache_session_path=str(cache_session_path),cache_session_sha256=sha(cache_session_path),cache_READY_path=str(ready_path),cache_READY_sha256=sha(ready_path),cache_sources=cache['sources'],origins=origins,engineering_gate_path=str(gatepath),engineering_gate_sha256=sha(gatepath),tiny_gate_path=str(tiny),tiny_gate_sha256=sha(tiny),continuation_gate_path=str(cgpath),continuation_gate_sha256=sha(cgpath))
    save(runtimepath,runtime);verify_runtime(runtimepath)
    metric=dict(schema='C063_external_inner_metric_v2',root=str(root),training_session_path=str(runtimepath),training_session_sha256=sha(runtimepath),jobs=jobs,sources=src,origins=metricorigins,matched_sources=matched['sources'],metric_labels=metriclabels,labels_read_only_after_PRE_METRIC_GATE=True,outer_or_confirmation_or_official_truth_used=False);save(metricpath,metric)
    dispatcher=dict(schema='C063_finite_six_head_dispatcher_v2',root=str(root),snapshot=str(snap),sources=src,runtime_session_path=str(runtimepath),runtime_session_sha256=sha(runtimepath),metric_session_path=str(metricpath),metric_session_sha256=sha(metricpath),shared_LIVE_path=str(cache_session_path.parent/'LIVE.json'),cache_driver_path=str(cache_session_path.parent/'DRIVER.json'),cache_completed_path=str(completion),cache_completed_sha256=sha(completion),max_local_workers=6,max_task_workers=14,stop_at_epoch=cache['stop_at_epoch'],python='D:/python/python.exe');save(dispatcherpath,dispatcher)
    out=dict(status='HEAD_CONFIGS_PREPARED',jobs_prepared=6,head_training_started=False,snapshot=str(snap),runtime_session_path=str(runtimepath),runtime_session_sha256=sha(runtimepath),metric_session_path=str(metricpath),metric_session_sha256=sha(metricpath),dispatcher_session_path=str(dispatcherpath),dispatcher_session_sha256=sha(dispatcherpath),sources=src,actual_two_epoch_calls=12,total_FIT_epochs=24,no_head_launch=True,no_outer_jobs=True)
    save(root/'HEAD_PREPARED.json',out);return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache-session',type=Path,default=HERE.parent/'SESSION.json');p.add_argument('--output-root',type=Path,default=HERE/'prepared_unlabelled_v2');a=p.parse_args();print(prepare(a.cache_session,a.output_root))
