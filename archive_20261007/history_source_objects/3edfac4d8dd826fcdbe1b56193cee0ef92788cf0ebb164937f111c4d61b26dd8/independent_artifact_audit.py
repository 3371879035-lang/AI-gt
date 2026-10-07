"""Read-only three-refit provenance and frozen saved-query-forward audit.

No optimizer, trajectory reconstruction, query-label archive, metric rerun,
worker/controller launch, or old artifact/source mutation is performed.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,pickle,sys,time,traceback
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def tree_sha(value):
    import torch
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
            for v in x:add(v)
        else:h.update(type(x).__name__.encode()+repr(x).encode()+b';')
    add(value);return h.hexdigest()
def control_gate(control,fit_ids,query_ids,parent):
    c=control;session=read(c['session']);r=read(c['result'])
    require(sha(c['session'])==c['session_sha256'] and session['sources']==c['sources'],'Historical control SESSION')
    for name,h in c['sources'].items():require(sha(Path(session['snapshot'])/name)==h,'Actual historical frozen source '+name)
    require(sha(c['result'])==c['result_sha256'] and r['stage']=='outer' and r['fold']==c['fold'] and
            r.get('sources',r.get('source_hashes'))==c['sources'],'Actual outer control source/role')
    for field in ('model','prediction','curves','data'):require(sha(c[field])==c[field+'_sha256'],'Control '+field+' hash')
    with np.load(c['data'],allow_pickle=False) as data:
        require(not {'query_y','selection_y','outer_y'}&set(data.files),'Historical control contains no query truth')
        require(np.array_equal(data['fit_ids'],fit_ids) and np.array_equal(data['query_ids'],query_ids),'Actual same FIT/query role IDs')
    with np.load(c['prediction'],allow_pickle=False) as data:
        require(np.array_equal(data['query_ids'],query_ids) and data['prediction'].shape==parent.shape,'Actual control prediction IDs')
        if c['kind']=='T2':require(np.array_equal(data['prediction'],parent),'Actual T2 parent function exact')
    if c['job_packet']:
        require(sha(c['job_packet'])==c['job_packet_sha256'],'Actual C063 job packet identity')
        job=read(c['job_packet']);require(job['stage']=='outer' and job['fold']==c['fold'],'Actual C063 packet role')
    inner=c['inner_ref']
    require(sha(inner['result'])==inner['result_sha256'] and sha(inner['prediction'])==inner['prediction_sha256'],
            'Actual own-inner control source frozen before outer')
    ir=read(inner['result']);require(ir['stage']=='inner' and ir['fold']==c['fold'] and
        ir.get('sources',ir.get('source_hashes'))==c['sources'],'Control own-inner recipe source')
    if c['kind']=='C063':
        require(r['selected_settings']==ir['selected_settings'] and r['selected_iterations']==ir['selected_iterations'],
                'C063 graph/budget selected only on actual own-inner')
    else:require(r['config']==ir['config'] and r['steps']==ir['steps'],'Historical own-inner frozen graph/budget')
    return dict(fold=c['fold'],kind=c['kind'],RESULT_sha256=c['result_sha256'],
                model_sha256=c['model_sha256'],prediction_sha256=c['prediction_sha256'],
                data_sha256=c['data_sha256'],curves_sha256=c['curves_sha256'],
                own_inner_RESULT_sha256=inner['result_sha256'],all_source_hashes_exact=True,
                actual_FIT_query_roles_exact=True,query_truth_not_loaded=True)

def main():
    started=time.monotonic();receipt=ROOT/'INDEPENDENT_ARTIFACT_AUDIT.json'
    require(not receipt.exists(),'Never overwrite an independent audit receipt')
    f=read(ROOT/'OUTER_FREEZE.json');complete=read(ROOT/'COMPLETED.json');launch=read(ROOT/'LAUNCH_SOURCE_BINDING.json')
    require(complete['three_blind_refits_completed'] and len(f['jobs'])==len(f['selected'])==3 and len(f['controls'])==8,
            'Only completed three-refit/eight-control protocol')
    require(f['graph_and_external_steps_frozen_before_truth'] and f['outer_reward_forbidden'],
            'Frozen selection and outer reward boundary')
    require(sha(ROOT/'OUTER_FREEZE.json')==launch['freeze_sha256'],'Launch freeze binding')
    require(sha(f['adapter_source'])==f['adapter_source_sha256'] and sha(f['provenance_source'])==f['provenance_source_sha256'],
            'Bound independent verifier/provenance sources')
    reviewed=read(f['reviewed_draft']);require(sha(f['reviewed_draft'])==f['reviewed_draft_sha256'],'Root-reviewed selection digest')
    for name in ('selected','controls','plans','seed','worker_sources','worker_session','worker_session_sha256','outer_metric_only_hashes'):
        require(f[name]==reviewed[name],'Frozen protocol matches exact root-reviewed draft '+name)
    require(sha(f['worker_session'])==f['worker_session_sha256'],'Frozen worker SESSION hash')
    session=read(f['worker_session']);snap=Path(session['snapshot']).resolve()
    require(session['sources']==f['worker_sources'],'Actual frozen Recovery source dictionary')
    for name,h in session['sources'].items():require(sha(snap/name)==h,'Frozen Recovery source bytes '+name)
    sys.path.insert(0,str(snap))
    import torch,column_runtime,recovery_model,resource_gate
    from threadpoolctl import threadpool_limits
    for mod in (column_runtime,recovery_model,resource_gate):
        require(Path(mod.__file__).resolve().parent==snap and sha(mod.__file__)==session['sources'][Path(mod.__file__).name],
                'Loaded exact frozen inference module '+mod.__name__)
    driver=read(ROOT/'DRIVER.json');require(resource_gate.alive(driver) is False,'Completed recorded driver is dead; never restart')
    driver_source=Path(driver['cmdline'][4]);require(sha(driver_source)==launch['driver_sha256'],'Executed diagnostic driver source binding')
    gate=read(ROOT/'PRE_METRIC_GATE.json');review=read(ROOT/'OUTER_REVIEW.json')
    require(gate['passed'] and gate['query_truth_not_opened'] and gate['outer_freeze_sha256']==sha(ROOT/'OUTER_FREEZE.json')
            and len(gate['checked'])==3,'Existing pre-metric blind gate complete')
    require(review['source_gate_sha256']==sha(ROOT/'PRE_METRIC_GATE.json') and not review['outer_feedback_to_controller']
            and review['outer_truth_not_used_for_training_or_selection'],'Independent metric consumes the exact earlier gate')
    require(complete['outer_review_sha256']==sha(ROOT/'OUTER_REVIEW.json') and complete['source_and_artifact_gate_precedes_metric'],
            'Normal completion binds the independent review')
    adapter=Path(f['adapter_source']).read_text(encoding='utf-8-sig')
    metric_body=adapter.split('def metrics(directory):',1)[1].split('def review(directory):',1)[0]
    require(metric_body.index("before=read(directory/'PRE_METRIC_GATE.json')")<metric_body.index('truth=npz(tp)')
            and metric_body.index('gate(directory)')<metric_body.index('truth=npz(tp)'),
            'Source control-flow checks immutable blind gate before truth load')
    require((ROOT/'PRE_METRIC_GATE.json').stat().st_mtime_ns <= (ROOT/'OUTER_REVIEW.json').stat().st_mtime_ns,
            'Preserved gate/review file-time corroboration')
    rows=[];controls=[];all_before={}
    with threadpool_limits(1),torch.no_grad():
        for job in f['jobs']:
            jid=job['id'];out=Path(job['out']);jp=ROOT/'jobs'/(jid+'.json');r=read(out/'RESULT.json')
            require(read(jp)==job and not any('truth' in k or 'selection' in k for k in job),'Original physical blind launch packet')
            require(job['stage']=='outer' and job['parent_checkpoint'] is None and job['sources']==session['sources'] and
                    r['stage']=='outer' and r['fold']==job['fold'] and r['sources']==job['sources'] and
                    r['config']==job['config'] and r['data_sha256']==job['data_sha256'],'Outer source/data/graph identity')
            chosen=next(s for s in f['selected'] if s['fold']==job['fold'])
            require(job['target_steps']==chosen['steps']==r['steps']==r['completed_steps']==r['target_steps'],
                    'Frozen external selected step is immutable')
            require(chosen['minimum_family_observation']>=8192 and
                    sha(chosen['source_result'])==chosen['source_result_sha256'] and
                    sha(chosen['external_metric'])==chosen['external_metric_sha256'] and
                    sha(chosen['job_packet'])==chosen['job_packet_sha256'],'Actual external-selected source/observation')
            require(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'] and
                    r['external_checkpoint_selection'] and not r['official_score_used'] and
                    'metrics' not in r and 'inner_score' not in r,'Unscored blind worker boundary')
            artifacts={}
            for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),
                             ('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
                path=out/name;h=sha(path);require(h==r[key],'Actual frozen artifact '+name);artifacts[name]=h;all_before[str(path)]=h
            all_before[str(out/'RESULT.json')]=sha(out/'RESULT.json');all_before[str(jp)]=sha(jp)
            require(sha(job['data'])==job['data_sha256'],'Actual lawful blind data container')
            with np.load(job['data'],allow_pickle=False) as data:
                require(set(data.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Query truth physically absent from worker data')
                # Deliberately do not load fit_y or any metric-only archive.
                qx=data['query_x'].copy();qids=data['query_ids'].copy();fitids=data['fit_ids'].copy()
            require(not set(fitids)&set(qids) and qx.shape==(len(qids),24),'Actual FIT/query roles and feature schema')
            with np.load(out/'prediction.npz',allow_pickle=False) as pred:
                saved=pred['prediction'].copy();require(np.array_equal(pred['query_ids'],qids),'Saved query ID order')
            gate_row=next(g for g in gate['checked'] if g['id']==jid)
            require(gate_row['RESULT_sha256']==sha(out/'RESULT.json') and gate_row['job_packet_sha256']==sha(jp)
                    and gate_row['prediction_sha256']==r['prediction_sha256'],'Existing pre-metric gate covers this actual artifact')
            curves=read(out/'CURVES.json');events=read(out/'STAGES.json')
            expected_points=[p for p in job['config']['checkpoints'] if p<=job['target_steps']]
            require([c['step'] for c in curves]==expected_points and all('selection' not in c for c in curves),
                    'Complete saved FIT-only checkpoint curve budgets')
            require([e['step'] for e in events]==list(range(1,job['target_steps']+1)) and
                    all(e['FIT_only'] and e['support_queries_disjoint'] for e in events),'All FIT event budgets/role flags')
            model=pickle.loads((out/'model.pkl').read_bytes());packet=pickle.loads((out/'checkpoint.pkl').read_bytes())
            bind=dict(data_sha256=job['data_sha256'],sources=job['sources'],stage='outer',fold=job['fold'],config=job['config'],seed=job['seed'])
            require(packet['schema']==recovery_model.SCHEMA and packet['identity']==bind and
                    packet['completed_steps']==packet['selected_steps']==job['target_steps'],'Strict checkpoint identity and fixed latest state')
            require(model.config==job['config'] and model.seed==job['seed'] and
                    model.completed_steps==model.steps==job['target_steps'] and
                    np.array_equal(model.fit_ids,fitids) and np.array_equal(model.query_ids,qids) and
                    not set(model.memory_ids)&set(qids),'Saved model graph/FIT memory/query exclusion')
            state=column_runtime.state_hash(model.net.state_dict());pre=model.pre.digest();rng=tree_sha(model.rng.bit_generator.state)
            require(state==r['latest_parameter_sha256']==packet['latest_parameter_sha256']==column_runtime.state_hash(packet['model'].net.state_dict())
                    and pre==r['preprocessing_sha256']==packet['preprocessing_sha256'],'Saved latest model/checkpoint/preprocessor exact')
            require(recovery_model.main_state_hash(model.net)==r['main_parameter_sha256']==packet['main_parameter_sha256']
                    and column_runtime.state_hash(model.selected_state)==packet['selected_parameter_sha256']==state,
                    'Selected/current fixed state and protected main parameters')
            opt_hash=tree_sha(packet['optimizer']);rng_hash=tree_sha((packet['numpy_rng'],packet['torch_rng']))
            values=model.predict(qx);cp_values=packet['model'].predict(qx)
            require(np.array_equal(values,saved) and np.array_equal(cp_values,saved),'Both saved model and checkpoint forward are byteexact to actual prediction')
            require(np.array_equal(values[:,0],qx[:,22]),'Old Iron retained exactly')
            require(column_runtime.state_hash(model.net.state_dict())==state and model.pre.digest()==pre and
                    tree_sha(model.rng.bit_generator.state)==rng and tree_sha(packet['optimizer'])==opt_hash
                    and tree_sha((packet['numpy_rng'],packet['torch_rng']))==rng_hash,
                    'Read-only inference changes no parameters/preprocessing/model RNG/optimizer/resume RNG')
            for control in f['controls']:
                if control['fold']==job['fold']:controls.append(control_gate(control,fitids,qids,qx[:,22:24]))
            rows.append(dict(id=jid,fold=job['fold'],steps=job['target_steps'],fit_rows=len(fitids),query_rows=len(qids),
                RESULT_sha256=sha(out/'RESULT.json'),job_sha256=sha(jp),data_sha256=job['data_sha256'],artifact_hashes=artifacts,
                saved_model_and_checkpoint_forward_exact=True,old_Iron_exact=True,actual_query_ID_order_exact=True,
                source_hashes_exact=True,FIT_only_curve_points=len(curves),FIT_only_events=len(events),
                optimizer_state_canonical_sha256=opt_hash,resume_RNG_canonical_sha256=rng_hash,
                read_only_forward_all_state_unchanged=True,optimizer_steps_performed=0))
    require(len(controls)==8,'All eight actual historical controls checked')
    require(all(sha(path)==h for path,h in all_before.items()),'Every audited worker source/artifact remains unchanged')
    record=dict(passed=True,status='THREE_FROZEN_BLIND_REFITS_INDEPENDENT_ARTIFACT_FORWARD_AUDIT_COMPLETE',
        captured_UTC=datetime.now(timezone.utc).isoformat(),audit_source_sha256=sha(__file__),
        outer_freeze_sha256=sha(ROOT/'OUTER_FREEZE.json'),reviewed_draft_sha256=f['reviewed_draft_sha256'],
        driver_identity=driver,recorded_driver_alive=False,driver_source_sha256=launch['driver_sha256'],
        exact_frozen_worker_sources=session['sources'],rows=rows,actual_historical_control_checks=controls,
        pre_metric_gate_sha256=sha(ROOT/'PRE_METRIC_GATE.json'),independent_metric_review_sha256=sha(ROOT/'OUTER_REVIEW.json'),
        independent_metric_process=review['independent_metric_process'],
        gate_hash_consumed_by_independent_metric=True,source_control_flow_gate_precedes_truth=True,
        gate_file_time_precedes_review_file_time=True,file_times_are_corroboration_not_immutable_attestation=True,
        query_truth_archive_loaded=False,raw_query_truth_read=False,outer_metrics_recomputed=False,
        stored_outer_metric_values_interpreted=False,optimizer_updates=0,training_trajectory_rebuilt=False,
        optimizer_or_training_entrypoint_invoked=False,original_sources_or_artifacts_changed=False,
        new_model_worker_or_controller_started=False,candidate_qualified=False,full_export_authorized=False,
        claim_scope='Independent immutable provenance and saved-feature-forward checks only; no predictive gain, convergence, noise floor, or official score claim.',
        elapsed_seconds=time.monotonic()-started)
    receipt.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,blind_refits=len(rows),actual_historical_controls=len(controls),saved_model_forward_exact=True,
                         checkpoint_forward_exact=True,optimizer_updates=0,query_truth_read=False,metric_reruns=0,receipt=str(receipt))))

if __name__=='__main__':
    try:main()
    except Exception:
        p=ROOT/'INDEPENDENT_ARTIFACT_AUDIT_FAILED.json'
        if not p.exists():p.write_text(json.dumps(dict(traceback=traceback.format_exc(),optimizer_updates=0,
            metric_reruns=0,query_truth_read=False),indent=2)+'\n',encoding='utf-8')
        raise
