"""Independent completed-artifact audit; no optimizer or optimization replay."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import gc,hashlib,json,pickle,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def local(p):
    p=Path(p).resolve();require(p.is_relative_to(ROOT),'Only this task directory');return p
def stat(v):
    a=np.asarray(v,float);return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()),mean=float(a.mean()))
def band(m):return m['strongest_registered_own_inner_control']['conditional_paired_gain']

def run():
    started=time.monotonic();s=read(ROOT/'SESSION.json');state=read(ROOT/'STATE.json');done=read(ROOT/'COMPLETED.json');live=read(ROOT/'LIVE.json')
    captured=datetime.now(timezone.utc).isoformat()
    require(done['completed_segments']==state['completed_segments']==54 and not live['running'],'Actual finite completion')
    for name,h in s['sources'].items():require(sha(local(Path(s['snapshot'])/name))==h,'Frozen source '+name)
    sys.path.insert(0,str(local(s['snapshot'])))
    import torch
    torch.set_num_threads(1)
    from column_runtime import state_hash
    from association_model import tree_hash,main_state_hash,SCHEMA
    checks=[];folds={};forward=[];total_states=0;ordinary_available=0;lineages=0
    paths=list((ROOT/'results').glob('*/RESULT.json'));require(len(paths)==54,'Exactly54 actual completed results')
    byfold={f:[] for f in ('dev0','dev1','dev2')}
    for rp in paths:
        out=rp.parent;r=read(rp);jp=ROOT/'jobs'/(r['id']+'.json');j=read(jp);m=read(out/'INNER_METRIC.json')
        require(r['sources']==j['sources']==s['sources'] and r['config']==j['config'],'Actual source/config binding')
        require(r['completed_steps']==j['target_steps']==m['completed_steps'],'Completed rung binding')
        require(r['data_sha256']==j['data_sha256']==sha(local(j['data'])),'Blind input immutable')
        for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
            require(sha(out/name)==r[key],'Actual artifact hash '+r['id']+' '+name)
        require(m['worker_RESULT_sha256']==sha(rp) and m['job_packet_sha256']==sha(jp),'Independent metric source/job binding')
        require(m['truth_packet_sha256']==s['plans'][r['fold']]['metric_truth_sha256'],'Stored metric-truth identity only; truth never opened')
        require(sha(local(m['loss_path']))==m['loss_sha256'],'Saved metric loss identity')
        require(not m['outer_truth_opened'] and m['selection_prediction_branch']=='matched_correct_support' and not m['wrong_branch_or_hinge_used_for_reward'],'Correct branch external own-inner only')
        require(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'] and r['external_checkpoint_selection'],'Actual worker isolation')
        for control in m['matched_actual_controls']:require(control['actual_frozen_sources_exact'] and control['actual_IDs_exact'],'Recorded parent gate')
        ordinary=m['ordinary_matched_checkpoint'];registered=s['ordinary_actual_checkpoints'][r['fold']]['checkpoints']
        require(ordinary['available']==(str(r['completed_steps']) in registered),'Only actually measured ordinary points')
        if ordinary['available']:
            old=registered[str(r['completed_steps'])]
            require(ordinary['source_RESULT_sha256']==old['result_sha256'] and ordinary['source_prediction_sha256']==old['prediction_sha256'] and ordinary['source_metric_sha256']==old['metric_sha256'],'Recorded actual ordinary same-step sources')
            ordinary_available+=1
        else:require('candidate_combined_delta' not in ordinary,'Unknown ordinary score not invented')
        byfold[r['fold']].append((r,j,m,out))
        checks.append(dict(id=r['id'],steps=r['completed_steps'],fold=r['fold'],RESULT_sha256=sha(rp),INNER_METRIC_sha256=sha(out/'INNER_METRIC.json'),
            model_sha256=r['model_sha256'],checkpoint_sha256=r['checkpoint_sha256'],prediction_sha256=r['prediction_sha256'],
            compact_CURVES_sha256=r['curves_sha256'],full_STAGES_sha256=r['stage_events_sha256'],ordinary_comparison_available=ordinary['available']))

    for fold,records in byfold.items():
        records.sort(key=lambda q:q[0]['completed_steps']);require(len(records)==18 and records[-1][0]['completed_steps']==32768,'18 fixed rungs per chain')
        latest=records[-1];best=max(records,key=lambda q:q[2]['metrics']['score']);row=state['jobs']['inner_A_margin_association_'+fold]
        require(row['best_steps']==best[0]['completed_steps'] and row['best_source_RESULT_sha256']==sha(best[3]/'RESULT.json'),'Actual external best source')
        require(row['last_RESULT_sha256']==sha(latest[3]/'RESULT.json') and row['status']=='stop','Actual final latest source/stop')
        final_curves=read(latest[3]/'CURVES.json');final_events=read(latest[3]/'STAGES.json');require(len(final_events)==32768,'Actual full saved events')
        query_data=np.load(local(row['base_job']['data']),allow_pickle=False);require(set(query_data.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Blind physical schema')
        qx=query_data['query_x'];qi=query_data['query_ids'];fitids=query_data['fit_ids'];query_data.close()
        curve_summary=[];previous=None;checkpoint_summaries=[]
        for i,(r,j,m,out) in enumerate(records):
            steps=r['completed_steps'];curves=read(out/'CURVES.json');require(curves==final_curves[:i+1] and curves[-1]['step']==steps,'Whole compact prefix exact')
            if previous:
                require(local(j['parent_checkpoint'])==previous[3]/'checkpoint.pkl' and j['parent_checkpoint_sha256']==previous[0]['checkpoint_sha256'],'Actual adjacent latest checkpoint continuation')
                lineages+=1
            else:require(not j.get('parent_checkpoint'),'Actual initial state has no fake parent')
            with (out/'checkpoint.pkl').open('rb') as f:pk=pickle.load(f)
            model=pk['model'];identity=dict(data_sha256=j['data_sha256'],sources=j['sources'],stage=j['stage'],fold=j['fold'],config=j['config'],seed=j['seed'])
            require(pk['schema']==SCHEMA and pk['identity']==identity and pk['completed_steps']==model.completed_steps==steps,'State identity/budget')
            require(model.config==r['config'] and model.seed==j['seed'],'Actual state source/recipe/seed')
            require(np.array_equal(model.fit_ids,fitids) and np.array_equal(model.query_ids,qi) and not(set(model.memory_ids)&set(qi)),'Actual state FIT/query roles')
            require(model.curves==curves and model.events==final_events[:steps],'All saved model event/curve prefixes exact')
            require(state_hash(model.net.state_dict())==pk['latest_parameter_sha256']==r['latest_parameter_sha256'],'Actual latest tensors')
            require(state_hash(model.selected_state)==pk['selected_parameter_sha256'] and pk['selected_steps']==model.steps==steps,'Fixed worker retains latest not external best')
            require(main_state_hash(model.net)==pk['main_parameter_sha256']==r['main_parameter_sha256'] and model.pre.digest()==pk['preprocessing_sha256']==r['preprocessing_sha256'],'Main tensors/FIT transform')
            require(tree_hash(pk['optimizer'])==pk['optimizer_tree_sha256']==r['optimizer_tree_sha256'],'Actual saved AdamW moments/state')
            require(tree_hash((pk['numpy_rng'],pk['torch_rng']))==pk['rng_tree_sha256']==r['rng_tree_sha256'] and tree_hash(model.rng.bit_generator.state)==tree_hash(pk['numpy_rng']),'Actual saved NumPy/Torch RNG')
            opt=pk['optimizer'];counts=[int(float(v['step'])) for v in opt['state'].values()]
            require(all(0<=v<=steps for v in counts) and (not counts if steps==0 else max(counts)==steps),'AdamW actual accumulated steps')
            require(all(group['lr']==.001 and group['weight_decay']==.0001 for group in opt['param_groups']),'Frozen optimizer recipe')
            require(all(torch.isfinite(v).all() for v in model.net.state_dict().values()),'Finite saved tensors')
            checkpoint_summaries.append(dict(steps=steps,parameter_sha256=r['latest_parameter_sha256'],optimizer_tree_sha256=r['optimizer_tree_sha256'],
                rng_tree_sha256=r['rng_tree_sha256'],AdamW_state_count=len(counts),AdamW_min_step=min(counts) if counts else 0,AdamW_max_step=max(counts) if counts else 0,
                adjacent_resume_source_exact=True,saved_event_prefix_exact=True))
            if out in (latest[3],best[3]):
                with (out/'model.pkl').open('rb') as f:saved_model=pickle.load(f)
                prediction=np.load(out/'prediction.npz',allow_pickle=False);saved=prediction['prediction'];require(np.array_equal(prediction['query_ids'],qi),'Saved prediction IDs')
                hashes_before=(state_hash(model.net.state_dict()),state_hash(saved_model.net.state_dict()),tree_hash(opt),tree_hash((pk['numpy_rng'],pk['torch_rng'])))
                with torch.no_grad():from_checkpoint=model.predict(qx);from_model=saved_model.predict(qx)
                hashes_after=(state_hash(model.net.state_dict()),state_hash(saved_model.net.state_dict()),tree_hash(opt),tree_hash((pk['numpy_rng'],pk['torch_rng'])))
                require(np.array_equal(from_checkpoint,saved) and np.array_equal(from_model,saved),'Saved model/checkpoint forward exact')
                require(hashes_before==hashes_after and np.array_equal(saved[:,0],qx[:,22]),'Forward preserves tensors/optimizer/RNG/oldIron')
                delta=(saved[:,1]-qx[:,23])/model.unit[1]
                forward.append(dict(fold=fold,steps=steps,roles=[name for name,point in [('best',best[3]),('latest',latest[3])] if point==out],
                    model_forward_exact=True,checkpoint_forward_exact=True,oldIron_exact=True,state_unchanged_by_forward=True,
                    normalized_query_correction_mean=float(delta.mean()),normalized_query_correction_std=float(delta.std()),
                    normalized_query_correction_RMS=float(np.sqrt(np.mean(delta*delta))),model_sha256=r['model_sha256'],checkpoint_sha256=r['checkpoint_sha256']))
                prediction.close();del saved_model,saved,from_model,from_checkpoint
            last=curves[-1];ordinary=m['ordinary_matched_checkpoint']
            curve_summary.append(dict(step=steps,FIT_score=last['training']['score'],inner_score=m['metrics']['score'],
                delta_strong=m['strongest_registered_own_inner_control']['candidate_combined_delta'],delta_ordinary=ordinary.get('candidate_combined_delta'),
                ordinary_available=ordinary['available'],correct_FIT_MAE=last['correct_FIT_MAE'],wrong_FIT_MAE=last['wrong_FIT_MAE'],
                gap=last['association_gap'],hinge=last['association_hinge'],wrong_correct_prediction_RMS=last['wrong_minus_correct_prediction_RMS'],
                auxiliary=last['auxiliary'],context_entropy=last['context_entropy'],floor_fraction=last['floor_fraction']))
            total_states+=1;previous=(r,j,m,out);del pk,model,opt;gc.collect()
        require(all(e['FIT_only'] and e['support_queries_disjoint'] and e['deranged_support_ID_fraction']==1 for e in final_events),'All actual episode roles')
        maxerr=max(abs(e['FIT_loss']-(e['FIT_MAE']+.01*e['auxiliary']+.1*e['association_hinge'])) for e in final_events)
        # Stored diagnostics are float32 scalars. Replaying only their scalar
        # algebra with the exact original operation order avoids imposing an
        # unrelated fixed float64 absolute tolerance as losses change scale.
        mae=torch.tensor([e['FIT_MAE'] for e in final_events],dtype=torch.float32)
        aux=torch.tensor([e['auxiliary'] for e in final_events],dtype=torch.float32)
        hinge=torch.tensor([e['association_hinge'] for e in final_events],dtype=torch.float32)
        stored_loss=torch.tensor([e['FIT_loss'] for e in final_events],dtype=torch.float32)
        reconstructed_loss=(mae+.01*aux)+.1*hinge
        require(torch.equal(stored_loss,reconstructed_loss),'Saved actual float32 risk equation bitexact')
        right=torch.tensor([e['correct_FIT_MAE'] for e in final_events],dtype=torch.float32)
        wrong=torch.tensor([e['wrong_FIT_MAE'] for e in final_events],dtype=torch.float32)
        require(torch.equal(hinge,torch.relu(torch.tensor(.001,dtype=torch.float32)+right-wrong)),'Actual float32 hinge formula bitexact')
        motion=dict(full_events=32768,risk_equation_max_float64_diagnostic_error=maxerr,risk_and_hinge_float32_bitexact=True,
            hinge_active_fraction=float(np.mean([e['association_hinge_active'] for e in final_events])),
            entire_gap=stat([e['association_gap'] for e in final_events]),last1024_gap=stat([e['association_gap'] for e in final_events[-1024:]]),
            entire_wrong_correct_prediction_RMS=stat([e['wrong_minus_correct_prediction_RMS'] for e in final_events]),
            last1024_wrong_correct_prediction_RMS=stat([e['wrong_minus_correct_prediction_RMS'] for e in final_events[-1024:]]),
            last1024_label_gradient=stat([e['label_gradient_norm'] for e in final_events[-1024:]]),
            last1024_row_attention_gradient=stat([e['row_attention_gradient_norm'] for e in final_events[-1024:]]),
            label_value_changed_fraction_min=min(e['actual_label_value_changed_fraction'] for e in final_events))
        folds[fold]=dict(best_steps=best[0]['completed_steps'],best_score=best[2]['metrics']['score'],best_delta_strong=best[2]['strongest_registered_own_inner_control']['candidate_combined_delta'],
            best_conditional_paired_band=band(best[2]),latest_steps=32768,latest_score=latest[2]['metrics']['score'],latest_delta_strong=latest[2]['strongest_registered_own_inner_control']['candidate_combined_delta'],
            latest_conditional_paired_band=band(latest[2]),curve_summary=curve_summary,association_motion=motion,all_checkpoint_state_provenance=checkpoint_summaries)
        print(json.dumps(dict(fold=fold,audited_states=len(records),saved_forwards_done=sum(f['fold']==fold for f in forward),best_steps=folds[fold]['best_steps'],latest_steps=32768),ensure_ascii=False),flush=True)
        del final_events,final_curves;gc.collect()
    require(total_states==54 and len(forward)==6 and ordinary_available==45 and lineages==51,'Actual bounded final audit counts')
    oldcut=ROOT/'readonly_review/CHECKPOINT_CUT_20261002T210212Z.json'
    require(sha(oldcut)=='0179312254a466b71124f5fe0a3cbff000051d8c26a27001e63bf3e302a379f1','Prior33cut preserved')
    report=dict(schema='association_final_independent_readonly_audit_v1',passed=True,captured_UTC=captured,SESSION_sha256=sha(ROOT/'SESSION.json'),
        COMPLETED_sha256=sha(ROOT/'COMPLETED.json'),sources=s['sources'],previous_cut_sha256=sha(oldcut),previous_cut_points=33,new_points_after_cut=21,
        total_completed_artifacts=54,checkpoint_model_AdamW_RNG_checks=54,actual_adjacent_latest_resume_links=51,saved_query_forward_checks=6,
        ordinary_actual_same_step_comparisons=45,unknown_later_ordinary_scores_fabricated=False,recorded_finite_completed=True,failures=0,
        optimizer_created=False,optimizer_updates=0,full_training_optimization_trajectory_rebuilt=False,query_feature_forward_only=True,
        own_inner_truth_or_outer_truth_or_original689_or_officiallabels_opened=False,processes_inspected=False,read_scope='Only this task directory',
        metric_claim_scope='Source and stored metric/packet identities checked; metrics not recomputed from unseen labels',
        artifacts=checks,folds=folds,saved_forwards=forward,elapsed_seconds=time.monotonic()-started,
        conclusion=['All54 actual completed sources/artifacts/metric bindings and saved state continuation are valid;21 are new after priorcut.',
            'Three best and three latest saved predictions reproduced exactly without creating or running an optimizer.',
            'The fixed margin did not establish robust support-label association or stable strong-parent improvement.',
            'Matching and deranging labels mostly produce nearly identical functions; diagnostic entropy and correction spread do not prove why.',
            'Completed finitecap does not prove the whole model family was fully trained or has no useful alternative.',
            'Development folds reused, row intervals conditional, original ordinary uses one forward versus margin two; no equal FLOPs or official score claim.'])
    dest=ROOT/'readonly_review'/('FINAL_AUDIT_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    dest.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,report=str(dest),sha256=sha(dest),artifacts=54,new_points=21,state_checks=54,saved_forwards=6,
        ordinary_comparisons=45,elapsed_seconds=report['elapsed_seconds'],folds={f:{k:v for k,v in row.items() if k not in ('curve_summary','all_checkpoint_state_provenance','best_conditional_paired_band','latest_conditional_paired_band')} for f,row in folds.items()}),ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:run()
    except Exception:
        text=traceback.format_exc();p=ROOT/'readonly_review'/('FINAL_AUDIT_FAILED_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
        p.write_text(json.dumps(dict(passed=False,traceback=text,optimizer_updates=0,full_optimization_rebuilt=False),ensure_ascii=False,indent=2)+'\n',encoding='utf-8');raise
