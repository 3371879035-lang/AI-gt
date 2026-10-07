"""Read-only post-training audit; never replay optimizer updates."""
from pathlib import Path
import json,os,sys,hashlib,time,traceback,math
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent
RUN=HERE.parent/'prepared_unlabelled_v2'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise ValueError('Preserve previous independent evidence '+str(p))
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def require(value,message):
    if not value:raise AssertionError(message)

def main():
    import psutil
    process=psutil.Process(os.getpid())
    write(HERE/'AUDIT_DRIVER.json',dict(pid=process.pid,created=process.create_time(),exe=process.exe(),cmdline=process.cmdline(),source=str(Path(__file__).resolve()),source_sha256=sha(__file__),before_source_data_state_work=True))
    start=time.monotonic()
    try:
        if (HERE/'AUDIT_COMPLETED.json').exists():raise ValueError('Completed independent audit must not repeat')
        runtimepath=RUN/'HEAD_RUNTIME.json';metricpath=RUN/'METRIC_SESSION.json';runtime=read(runtimepath)
        snap=Path(runtime['snapshot']);sys.path.insert(0,str(snap))
        import numpy as np,torch,head_common as common,composed_risk_head as head
        torch.set_num_threads(1)
        original_check=common.check;checks=[]
        def counted(path,expected):original_check(path,expected);checks.append(str(path))
        common.check=counted
        runtime=common.verify_runtime(runtimepath);metric=common.verify_metric_session(metricpath)
        done=read(RUN/'HEAD_COMPLETED.json');tg=read(RUN/'HEAD_TRAINING_GATE.json');pg=read(RUN/'PRE_METRIC_GATE.json');summary=read(RUN/'SUMMARY.json')
        for gate in (done,tg):
            require(gate['sources']==runtime['sources'],'Completed source binding differs')
            require(gate['runtime_session_sha256']==sha(runtimepath),'Runtime binding differs')
            require(gate['metric_session_sha256']==sha(metricpath),'Metric binding differs')
        require(done['status']=='completed' and done['trained_jobs']==6 and done['archived_checkpoints']==78 and tg['passed'] is True and tg['query_truth_read'] is False,'Finite training completion mismatch')
        require(pg['passed'] is True and pg['checkpoint_count']==78 and pg['metric_labels_hashed_or_loaded'] is False and pg['training_states_deserialized'] is False,'Independent metric pre-truth gate mismatch')
        require(summary['source_hashes']==runtime['sources'] and summary['outer_or_official_truth_read'] is False,'Metric summary source/scope differs')
        rows=[];archives={};packets={};inference_checks=0;control_checks=0
        for jp in runtime['jobs']:
            j=read(jp);out=Path(j['out']);rec=read(out/'RESULT.json');selection=read(out/'SELECTED.json');manifest=read(out/'CHECKPOINTS.json');curves=read(out/'CURVES.json')
            require(rec['status']=='completed' and rec['job_sha256']==sha(jp) and rec['source_hashes']==runtime['sources'] and rec['runtime_session_sha256']==sha(runtimepath),'Job completed source mismatch')
            require(rec['query_truth_physically_absent'] is True and rec['checkpoint_selection_performed'] is False and rec['actual_optimizer_and_RNG_archived'] is True,'Worker physical blind/state proof differs')
            require([c['epoch'] for c in curves]==list(range(0,121,10))==manifest['checkpoint_epochs'],'13 complete curves missing')
            for role in ('optimizer','query'):counted(j[role+'_capsule']['path'],j[role+'_capsule']['sha256'])
            fit=common.packet(j['optimizer_capsule']['path'],('fit_x','fit_y','fit_ids','fit_idx','fit_parent','names'))
            query=common.packet(j['query_capsule']['path'],('query_x','query_ids','query_parent','names'))
            require(not (set(map(str,fit['fit_ids']))&set(map(str,query['query_ids']))),'FIT/query ID overlap')
            packets[j['id']]=(fit,query);points=[];step_counts=[];state_hashes=[]
            for point in manifest['checkpoints']:
                for stem in ('model','prediction','curve','training_state'):counted(point[stem+'_path'],point[stem+'_sha256'])
                require(point['source_hashes']==runtime['sources'] and point['training_state_label_free'] is True and point['actual_optimizer_and_RNG_saved'] is True,'Checkpoint state proof/source differs')
                state=torch.load(point['training_state_path'],map_location='cpu',weights_only=False)
                require(state['schema']=='C063_unlabelled_training_state_v1' and state['completed_epoch']==point['epoch'],'Actual training state epoch/schema differs')
                require(head._training_value_hash({k:v for k,v in state.items() if k!='training_state_sha256'})==state['training_state_sha256'],'Training state semantic digest differs')
                require(state['training_binding']==point['training_binding'] and state['training_binding']['job_sha256']==sha(jp) and state['training_binding']['source_hashes']==runtime['sources'],'Training state exact caller source differs')
                require(state['binding']['config']==j['config'] and state['binding']['phase']=='inner_train' and state['binding']['fixed_epochs']==120,'Fixed source recipe/budget differs')
                for k,arr in (('FIT_x',fit['fit_x']),('FIT_y',fit['fit_y']),('FIT_parent',fit['fit_parent']),('query_x',query['query_x']),('query_parent',query['query_parent'])):
                    require(state['binding']['array_bindings'][k]==head.array_sha256(arr),'Actual state array binding differs '+k)
                expected=point['epoch']*math.ceil(len(fit['fit_x'])/256)
                require(state['optimizer_steps']==expected,'Actual AdamW FIT update counter differs')
                opt=state['optimizer_state_dict'];ids=[p for g in opt['param_groups'] for p in g['params']]
                if expected:
                    require(set(opt['state'])==set(ids),'AdamW moments missing')
                    for m in opt['state'].values():
                        require(float(m['step'])==expected and torch.isfinite(m['exp_avg']).all().item() and torch.isfinite(m['exp_avg_sq']).all().item(),'AdamW moments step/finite gate')
                else:require(not opt['state'],'Epoch0 must preserve empty optimizer')
                rng=np.random.default_rng();rng.bit_generator.state=state['numpy_rng_state']
                require(isinstance(state['torch_cpu_rng_state'],torch.Tensor) and state['torch_cpu_rng_state'].dtype==torch.uint8 and state['torch_cpu_rng_state'].device.type=='cpu','Torch CPU RNG state invalid')
                prediction=common.packet(point['prediction_path'],('query_ids','prediction','parent'))
                require(np.array_equal(prediction['query_ids'],query['query_ids']) and np.array_equal(prediction['parent'],query['query_parent']) and np.array_equal(prediction['prediction'][:,0],query['query_parent'][:,0]),'Checkpoint query ID/parent/Iron differs')
                require(read(point['curve_path'])==curves[point['epoch']//10] and state['curves']==curves[:point['epoch']//10+1],'Full real curve prefix differs')
                require(state['checkpoint_epochs']==list(range(0,point['epoch']+1,10)),'Actual checkpoint prefix differs')
                if point['epoch'] in {selection['selected_epoch'],120}:
                    live_rng=torch.get_rng_state().clone()
                    try:model=head.ComposedRiskHead.load(point['model_path']);replay=model.predict(query['query_x'],query['query_parent'])
                    finally:torch.set_rng_state(live_rng)
                    require(np.array_equal(replay,prediction['prediction']),'Selected/endpoint saved inference not exact')
                    require(head._coupling_hash(model)==state['coupling_state_sha256'],'Saved model and actual training weights differ')
                    anchor,log_value=model.original_state(fit['fit_x'])
                    require(head._reference_hash(model,anchor,log_value)==state['binding']['immutable_reference_sha256']==rec['immutable_reference_sha256'],'Saved original/reference/normalization changed')
                    require(not any(p.requires_grad or p.grad is not None for p in model.original.parameters()),'Original expert gradients were enabled')
                    inference_checks+=1
                step_counts.append(expected);state_hashes.append(state['coupling_state_sha256']);points.append(dict(point,prediction=prediction['prediction']))
            require(selection['selected_epoch'] in list(range(0,121,10)) and selection['source_hashes']==runtime['sources'],'Own-inner frozen selection differs')
            selectedpoint=next(p for p in manifest['checkpoints'] if p['epoch']==selection['selected_epoch'])
            for stem in ('model','prediction','curve','training_state'):require(selection['checkpoint'][stem+'_sha256']==selectedpoint[stem+'_sha256'],'Selected artifact source binding differs')
            archives[j['id']]=dict(job=j,points=points,selection=selection)
            rows.append(dict(job_id=j['id'],fold=j['fold'],risk=j['risk'],selected_epoch=selection['selected_epoch'],actual_completed_epochs=120,FIT_rows=len(fit['fit_x']),query_rows=len(query['query_x']),actual_endpoint_optimizer_steps=step_counts[-1],checkpoint_count=13,distinct_actual_coupling_hash_count=len(set(state_hashes)),elapsed_seconds=rec['elapsed_seconds'],fit_curve_at_selected=curves[selection['selected_epoch']//10],fit_curve_at_endpoint=curves[-1],RESULT_sha256=sha(out/'RESULT.json'),CHECKPOINTS_sha256=sha(out/'CHECKPOINTS.json'),SELECTED_sha256=sha(out/'SELECTED.json')))
        # Full artifact/source/ID/state audit gate is persisted before reading
        # only the already permitted own-inner metric labels.
        write(HERE/'PRE_AUDIT_INNER_METRIC_GATE.json',dict(passed=True,jobs=6,checkpoints=78,source_hashes=runtime['sources'],runtime_sha256=sha(runtimepath),metric_session_sha256=sha(metricpath),artifact_hash_checks=len(checks),own_inner_metric_labels_read=False,outer_or_official_truth_read=False))
        import head_metric
        truths={}
        for fold,route in metric['metric_labels'].items():
            counted(route['path'],route['sha256'])
            with np.load(route['path'],allow_pickle=False) as z:
                require(not set(z.files)&{'query_y','outer_y','test_labels','official_y'},'Forbidden target file route')
                truths[fold]=dict(query_ids=z['query_ids'].copy(),selection_y=z['selection_y'].copy())
        for jid,value in archives.items():
            j=value['job'];truth=truths[j['fold']];fit,query=packets[jid]
            require(np.array_equal(truth['query_ids'],query['query_ids']),'Own-inner labels/ID mismatch')
            chosen,table=head_metric.choose_epoch(truth['selection_y'],value['points'])
            require(chosen['epoch']==value['selection']['selected_epoch'] and table==value['selection']['checkpoint_metrics'],'All13 own-inner metric curves or fixed selection not exact')
        for origin in metric['origins']:
            for stem in ('job','warm_checkpoint','warm_metadata','actual_control_RESULT','actual_control_model','actual_control_prediction','actual_control_curves','parent_metadata'):counted(origin[stem+'_path'],origin[stem+'_sha256'])
            result=read(origin['actual_control_RESULT_path']);job=read(origin['job_path']);query=next(v[1] for jid,v in packets.items() if archives[jid]['job']['fold']==origin['fold'])
            require(result['source_hashes']==metric['matched_sources'] and result['job_sha256']==sha(origin['job_path']) and result['stage']=='inner' and result['seed']==261001,'Actual historical control source/recipe differs')
            old=head._original.WarmChannelCoupling.load(origin['actual_control_model_path']);pred=common.packet(origin['actual_control_prediction_path'],('query_ids','prediction','parent'))
            require(np.array_equal(old.predict(query['query_x'],query['query_parent']),pred['prediction']),'Historical actual C063 saved inference not exact')
            require(np.array_equal(pred['query_ids'],query['query_ids']) and np.array_equal(pred['parent'],query['query_parent']),'Historical control pairing differs')
            recomputed=head_metric.full_metric(truths[origin['fold']]['selection_y'],pred['prediction'])
            selected=next(v['selection'] for v in archives.values() if v['job']['fold']==origin['fold'])
            require(recomputed==selected['actual_old_C063_control'],'Historical control double target metric differs')
            control_checks+=1
        for row in summary['records']:
            actual=archives[row['job_id']]['selection']
            for key in ('candidate','actual_old_C063_control','actual_W07_parent','delta_score_vs_old_C063','delta_score_vs_W07'):require(row[key]==actual[key],'Summary metric/selection differs')
        review=dict(schema='C063_completed_six_heads_read_only_independent_audit_v1',status='passed_LOCAL_ONLY',root=str(RUN),source_hashes=runtime['sources'],runtime_sha256=sha(runtimepath),metric_session_sha256=sha(metricpath),completed_jobs=6,checkpoint_count=78,actual_optimizer_state_check_count=78,all_source_artifact_packet_ID_state_curve_hashes_passed=True,all78_own_inner_metric_curves_exact=True,selected_and_endpoint_saved_inference_checks=inference_checks,historical_control_saved_inference_and_metric_checks=control_checks,rows=rows,artifact_hash_check_count=len(checks),optimizer_updates_replayed=0,full_optimization_trajectories_rebuilt=False,only_own_inner_metric_truth_read_after_audit_gate=True,outer_or_official_truth_read=False,actual_runtime_has_full120_and_moments=True,no_runtime_failure_inferred_from_short_elapsed_alone=True,no_new_candidate_claim=True,elapsed_seconds=time.monotonic()-start)
        write(HERE/'ARTIFACT_REVIEW.json',review)
        write(HERE/'AUDIT_COMPLETED.json',dict(status='completed',source_sha256=sha(__file__),runtime_sha256=sha(runtimepath),review_path=str(HERE/'ARTIFACT_REVIEW.json'),review_sha256=sha(HERE/'ARTIFACT_REVIEW.json'),completed_jobs=6,checkpoints=78,optimizer_updates_replayed=0))
        print(json.dumps(dict(status='passed',jobs=6,checkpoints=78,selected_endpoint_inference_checks=inference_checks,control_checks=control_checks,artifact_hash_checks=len(checks),elapsed_seconds=time.monotonic()-start),ensure_ascii=False))
    except Exception:
        write(HERE/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc(),source_sha256=sha(__file__),optimizer_updates_replayed=0));raise

if __name__=='__main__':main()
