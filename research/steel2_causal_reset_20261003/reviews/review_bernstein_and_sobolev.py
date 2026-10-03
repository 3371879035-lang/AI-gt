"""Close root-read P10 formal family and P11 internal pair, separate rewards."""
from pathlib import Path
import sys,json,math,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from research_policy import prefix_replay
ids=[f'DREAM_P10_{a}_dev{f}' for a in ('Signed','Monotone') for f in (0,1)]
results={i:read(ROOT/'results'/(i+'.json')) for i in ids};rows=[];bindings=[]
for fold in ('dev0','dev1'):
    c=results['DREAM_P10_Signed_'+fold];t=results['DREAM_P10_Monotone_'+fold]
    row=dict(fold=fold,control_delta_vs_W07=c['score_delta_vs_same_local_parent'],treatment_delta_vs_W07=t['score_delta_vs_same_local_parent'],treatment_delta_vs_control=t['metrics']['score']-c['metrics']['score'])
    for arm,r in [('control',c),('treatment',t)]:
        j=read(ROOT/'jobs'/(r['job_id']+'.json'));curve=read(r['curves_path']);e=r['selected_settings']['epochs']
        assert r['status']=='completed' and not r['outer_labels_used_for_selection'] and not r['official_scores_used_for_fit_calibration_or_reward']
        for n,h in j['source_files'].items():assert sha(Path(j['source_directory'])/n)==h
        for k in ('source_hash','seed','dataset_sha256','protocol_sha256','parent_recipe_hash'):assert j[k]==r[k]
        assert sha(r['model_path'])==r['model_sha256'] and len(curve['refit'])==e+1
        chosen=next(x for x in curve['selection'] if x['epoch']==e)
        assert math.isclose(chosen['selection_iron_mae_t'],min(x['selection_iron_mae_t'] for x in curve['selection']),abs_tol=1e-10)
        cold_path=ROOT/'artifacts'/r['job_id']/'FRESH_COLD_REPLAY.json';cold=read(cold_path)
        assert cold['fresh_process_bitwise'] and not cold['labels_accessed'] and cold['Time_bitwise_matched_parent']
        assert r['metrics']['wmape_time']==r['parent_metrics']['wmape_time']
        row[arm]=dict(selected_epoch=e,selection_epochs=len(curve['selection'])-1,initial_fit_t=curve['selection'][0]['fit_iron_mae_t'],last_fit_t=curve['selection'][-1]['fit_iron_mae_t'],selected_inner_t=chosen['selection_iron_mae_t'],last_inner_t=curve['selection'][-1]['selection_iron_mae_t'],refit_last_fit_t=curve['refit'][-1]['fit_iron_mae_t'],outer_mae_t=r['metrics']['mae'][0],parent_outer_mae_t=r['parent_metrics']['mae'][0],fresh_cold_bitwise=True,selection_diagnostics=curve['selection_diagnostics'],refit_diagnostics=curve['refit_diagnostics'])
        bindings.append(dict(job=r['job_id'],result_sha256=sha(ROOT/'results'/(r['job_id']+'.json')),curve_sha256=sha(r['curves_path']),cold_sha256=sha(cold_path),source_hash=r['source_hash']))
    rows.append(row)
event=dict(event_id='MODEL_P10_complete_family',family='MODEL_DREAM_PARALLEL_THIRD_COLD_IRON_BERNSTEIN_SHAPE',problem_id='P2',expected_folds=['dev0','dev1'],completed_folds=['dev0','dev1'],complete_family=True,evidence_valid=True,metric_scope='local_outer_matched_parent',training_matches_serving=True,decision='reject_recipe',
    diagnosis='Both cold Iron graphs learn from ~98t to24-25t fit error, but remain roughly5t worse than matched W07 on outer folds; monotone treatment also loses signed control on both. Signed trajectory stays positive, so reachability constraint is inactive and no isolated causal conclusion about monotonicity is warranted. Near-budget minimum is not convergence/noise-floor proof. Stop fixed graph without degree/channel/lr/seed/epoch rescue.',
    mean_delta_vs_exact_control=sum(q['treatment_delta_vs_control'] for q in rows)/2,mean_delta_vs_matched_parent=sum(q['treatment_delta_vs_W07'] for q in rows)/2,
    rejected_module_sha256='50494d74f82ad8af930ca9cb015f6a0be70ec303cc81528f6dd6a28a52b6c6b7',rejected_configs=[results[ids[0]]['config'],results[ids[-1]]['config']],
    recipe_hash=hashlib.sha256(json.dumps(dict(source=results[ids[-1]]['source_hash'],config=results[ids[-1]]['config']),sort_keys=True).encode()).hexdigest(),rows=rows,result_bindings=bindings,
    local_only=True,official_feedback_used=False,all_development_reused=True,dev0_engineering_replay_not_independent=True,candidate=False,
    root_read_full_source_results_all_selection_refit_curves=True,time=now())
ledger=read(ROOT/'REVIEW_LEDGER.json',[]);assert not any(q['event_id']==event['event_id'] for q in ledger)
ledger.append(event);put(ROOT/'REVIEW_LEDGER.json',ledger);put(ROOT/'reviews/BERNSTEIN_IRON_ROOT_RESULT_REVIEW.json',event)
put(ROOT/'POLICY_REPLAY.json',prefix_replay(ledger));put(ROOT/'reviewed_jobs.json',sorted(set(read(ROOT/'reviewed_jobs.json',[]))|set(ids)))
H=ROOT/'model_dream/after_p8_feedback';E=H/'actual_engineering';r=read(E/'COMPACT.json')
assert r['status']=='ENGINEERING_FINISHED' and not r['pending'] and not r['outer_scored']
assert sha(H/'sobolev_component.py')=='d6ac92d776c3cd8f851367901ee56aff52921aa8502eaea450ff15bc2d1ef73f'
assert sha(E/'run.py')=='e2f18b82942c78a61079f7fe5f9f42924e3e9f62eb3dbfbc9821fb54ccf128f6'
arms={};pb=[]
for arm,item in r['results'].items():
    assert item['exit_code']==0;a=item['summary'];private=E/'PRIVATE'/arm
    c=read(private/'CURVES.json');detail=read(private/'REPORT.json');man=read(private/'ARTIFACT_MANIFEST.json')
    for n,h in man.items():assert sha(private/n)==h
    assert a['same_cold_exact'] and a['fresh_cold_exact'] and a['iron_unchanged'] and not a['outer_targets_decoded'] and not a['outer_scored']
    assert a['available_min_gib']>=5 and a['total_actual_epochs']<=520 and a['selected_epoch']==0
    assert len(c['selection_prelearning'])==len(c['refit_prelearning'])==80
    assert min(c['selection_fine'],key=lambda q:q['selection_time_mae_min'])['epoch']==0 and len(c['refit_fine'])==1
    assert a['teacher_count']==13 and a['teacher_serving_max_abs_min']==0 and a['teacher_fd_relative_max']<1e-5 and a['student_mixed_fd_relative']<1e-5
    for stage in ('selection','refit'):
        assert len(detail['teacher_identity'][stage])==13 and all(q['query_overlap']==0 for q in detail['teacher_identity'][stage])
    arms[arm]=dict(**a,fine_initial_fit_min=c['selection_fine'][0]['fit_time_mae_min'],fine_last_fit_min=c['selection_fine'][-1]['fit_time_mae_min'],fine_last_inner_min=c['selection_fine'][-1]['selection_time_mae_min'])
    pb.append(dict(arm=arm,private_report_sha256=sha(private/'REPORT.json'),curve_sha256=sha(private/'CURVES.json'),artifact_manifest_sha256=sha(private/'ARTIFACT_MANIFEST.json')))
review=dict(status='ROOT_REVIEWED_COMPLETE_DEV0_INTERNAL_PAIR',event_id='MODEL_P11_COMPLETE_DEV0_INTERNAL_PAIR',family='MODEL_DREAM_P11_PARTIAL_COMPONENT_SOBOLEV',problem_id='P2',time=now(),
    metric_scope='internal_selection_only',complete_internal_pair=True,complete_formal_family=False,policy_numeric_reward_emitted=False,actual_fits=4,actual_epochs=sum(a['total_actual_epochs'] for a in arms.values()),arms=arms,private_bindings=pb,
    source_sha256=sha(H/'sobolev_component.py'),helper_sha256=sha(E/'run.py'),actual_compact_sha256=sha(E/'COMPACT.json'),root_gate_sha256=sha(ROOT/'reviews/SOBOLEV_COMPONENT_SOURCE_ROOT_REVIEW.json'),
    root_read_full_source_helper_reports_all_prelearning_fine_refit_curves=True,outer_scored=False,decision='STOP_CURRENT_FINELEARNING_RECIPE_RETURN_RETENTION_CAUSAL_FEEDBACK',
    diagnosis='Derivative supervision lowers value and input-Jacobian retention errors and improves internal control by0.0512176min. Both select post80prelearning fineepoch0, still0.3055/0.3567min behind W07; finelearning drops fit4.70 to3.09/3.08 but inner worsens5.30/5.35 to5.98/6.22. Actual canonical13 replay exact and derivatives/cold pass. No numerical implementation failure or global distillation rejection; partial OOF-minus-infit boundary and imperfect retention remain distinct hypotheses.',
    teacher_scope='13 in-fit neural components mass.42767857; not full19 or honestOOF; teacher retained in serving',float64_copy_derivative_evidence_distinct_from_native_float32_replay=True,
    development_reused=True,official_feedback_used=False,candidate=False,large_gain_established=False)
put(ROOT/'reviews/SOBOLEV_COMPONENT_ROOT_ENGINEERING_RESULT_REVIEW.json',review)
el=read(ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json',[]);assert not any(q['event_id']==review['event_id'] for q in el)
el.append(dict(event_id=review['event_id'],family=review['family'],problem_id='P2',family_complete=False,complete_internal_pair=True,metric_scope='internal_selection_only',root_review_sha256=sha(ROOT/'reviews/SOBOLEV_COMPONENT_ROOT_ENGINEERING_RESULT_REVIEW.json'),policy_reward_emitted=False,outer_scored=False,time=now()))
put(ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json',el)
print(json.dumps(dict(status='P10_FORMAL_P11_INTERNAL_ROOT_REVIEWED',P10_rows=rows,P11_control_gain_min=arms['value_only']['selected_inner_mae_min']-arms['sobolev']['selected_inner_mae_min'])))
