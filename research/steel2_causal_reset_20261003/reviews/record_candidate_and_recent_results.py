"""Root state and concise evidence after completed real work; no fits."""
from pathlib import Path
import sys,json,math,hashlib,datetime
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from runner import put,read,sha,now
F=R/'reviews/function_train_roworder_forensic/ACTUAL'
d=read(F/'REPORT.json');before=read(F/'ORIGINAL_HASHES_BEFORE_AFTER.json')
assert before['all_equal'] and before['before']==before['after']
assert all(sha(R/p)==h for p,h in before['after'].items())
arms={}
for k,v in d['reports'].items():
    assert v['net_state_before']==v['net_state_after'] and v['prep_state_unchanged']
    assert v['actual_fits']==v['labels_read']==0 and not v['tolerance_defined']
    fresh=d['fresh'][k]
    assert read(F/(k+'_COLD_EXIT.json'))['returncode']==0
    for target in ('Iron_t','Time_min'):
        assert fresh['comparison'][target]['array_equal'] and fresh['comparison'][target]['bitwise_equal']
        assert v['comparisons']['saved_input_same_order_vs_expected'][target]['bitwise_equal']
    arms[k]=dict(rows=v['rows'],maximum_Time_batch_order_error_min=max(x['Time_min']['maxAbs'] for x in v['comparisons'].values()),maximum_Time_relative_error=max(x['Time_min']['maxRel'] for x in v['comparisons'].values()),Iron_all_variants_exact=all(x['Iron_t']['bitwise_equal'] for x in v['comparisons'].values()),same_order_and_fresh_exact=True,explicit_actual_float64_graph=all(x=='torch.float64' for x in v['actual_dtypes']['network'].values()),state_unchanged=True,cold_identity=read(F/(k+'_COLD_PROCESS.json')))
assert max(v['maximum_Time_batch_order_error_min'] for v in arms.values())<=5.684341886080802e-14
P=R/'model_dream/after_corruption_diagnostic_feedback/frozen_unstarted_transitions_engineering_8addbbd965b2/PRIVATE/transitions'
curves={}
for stage in ('selection','refit'):
    c=read(P/(stage+'_CURVES.json'))['curves']
    for z in c:
        for key in ('fit_time_mae_min','selection_time_mae_min'):
            if key in z:assert math.isfinite(z[key])
    curves[stage]=dict(rows=len(c),first_fit_min=c[0]['fit_time_mae_min'],last_fit_min=c[-1]['fit_time_mae_min'],last_clock=c[-1]['epoch'],curve_sha256=sha(P/(stage+'_CURVES.json')))
    if stage=='selection':
        b=min(c,key=lambda x:x['selection_time_mae_min'])
        curves[stage].update(selected_epoch=b['epoch'],best_inner_min=b['selection_time_mae_min'],last_inner_min=c[-1]['selection_time_mae_min'],matched_parent_inner_min=4.989935768899486)
review=dict(status='ROOT_REVIEWED_ZERO_FIT_FORENSIC_TRANSITIONS_COMPLETED_RECOVERED_EVIDENCE',time=now(),models=arms,curves=curves,new_fits=0,new_labels_read=0,original_transitions_calls=2,original_transitions_epochs=799,original_sources_evidence_hashes_unchanged=True,paired_complete=False,outer_scored=False,benefit_established=False,candidate=False,policy_reward_emitted=False,interpretation='All same-order and fresh predictions exactly reproduce saved outputs. Row order and batch shape perturb Time by at most5.684e-14min in a fixed float64 graph; Iron and preprocessing state remain unchanged. This is numerical compatibility evidence at measured batches, not a mathematical all-input proof. Original exact roworder assertion is preserved and not satisfied; it was an overstrict engineering gate, not observed scientific model failure. No tolerance or learner change applied. Original diagonal refit/terminal missing models remain unrecoverable, so pair remains incomplete. This transitions inner result is not better than W07 and no candidate is created.')
put(R/'reviews/FUNCTION_TRAIN_ROWORDER_FORENSIC_ROOT_REVIEW.json',review)
l=read(R/'model_execution/ENGINEERING_REVIEW_LEDGER.json',[])
event='MODEL_FUNCTION_TRAIN_ROWORDER_FORENSIC'
if not any(x['event_id']==event for x in l):
    l.append(dict(event_id=event,family='MODEL_DREAM_FUNCTION_TRAIN',problem_id='P2',family_complete=False,complete_internal_pair=False,metric_scope='zero_fit_recovery_with_existing_internal_curves',root_review_sha256=sha(R/'reviews/FUNCTION_TRAIN_ROWORDER_FORENSIC_ROOT_REVIEW.json'),policy_reward_emitted=False,outer_scored=False,time=now()));put(R/'model_execution/ENGINEERING_REVIEW_LEDGER.json',l)

final=read(R/'releases/information_candidate/FINAL_REVIEW.json')
state=read(R/'CURRENT_STATE.json')
state.update(latest_update_utc=now(),diagnostic_submission=dict(status='ROOT_VERIFIED_NEW_FIXED_CLOCK_CONTROL_READY_USER_ONLY',candidate=final['candidate'],package=final['package'],zip_sha256=final['zip_sha256'],reference_official96_5136=True,new_score=None,matched_reference_cold_export=True,changed_training_mechanism='disable SAM perturbation at fixed11 optimizer-update epochs',five_daily_submissions_user_reported_unused=True,manual_submit_only=True,final_review='releases/information_candidate/FINAL_REVIEW.json'),latest_internal_pairs=dict(groupsort='ROOT complete2arms2048updates; bothparent0. Unconstrainedfit improves butbestinner6.374>W074.990; constrained15min, no convergenceclaim; fixedrecipeSTOP',cherry='ROOT complete4fits640sweeps;502 acceptedmoves improvefit butinner28.296>control27.207>W0720.112t; fixedrecipeSTOP',function_train='diagonal selected zero-fitcold recovered. Transitions2fits799epochs complete, roworderassertionfailed; new0fitforensic all3fresh/same exact andmax batchTimeerror5.684e-14min. Originaloldsource unchanged andmissingdiagonalrefit/terminalnotrecovered;pairincomplete'),current_autonomous_research=dict(after_sensitivity_migration_feedback='Model public localSTOP afteractualTabR/contextcoverageaudit, notoveralltermination',research_policy_reset_after_complete_failures='Independentmodel autonomously checking distinct latent-label-pooling/postpooldecoder mechanism vsoldresidualpairpool; SOURCEinprogress, nottraining/gain'),CPU_authorization='Latest user permits about90percent; actualtotalcap20of22, native1perworker, preimport5.9GiB/runtime5GiB, foreignprocesses untouched',official_improvement_established=False)
put(R/'CURRENT_STATE.json',state)
plan=read(R/'RESEARCH_PLAN.json');plan.update(latest_update_utc=now(),current_internal_frontiers=state['latest_internal_pairs'],CPU_authorization=state['CPU_authorization'],current_autonomous_research=state['current_autonomous_research'],information_candidate='releases/information_candidate/FINAL_REVIEW.json: actual11epochs+coldexport+42historicalcontentdedup; scoreunknown, useronlysubmit, no guaranteeddiagnosis');put(R/'RESEARCH_PLAN.json',plan)
settings=read(R/'SETTINGS.json');settings['cpu_authorization']=state['CPU_authorization'];put(R/'SETTINGS.json',settings)
paragraph='\n最新覆盖 '+now()+': '+json.dumps(dict(latest_internal_pairs=state['latest_internal_pairs'],candidate=state['diagnostic_submission'],autonomous_research=state['current_autonomous_research'],CPU=state['CPU_authorization']),ensure_ascii=False)+'\n'
with (R/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:f.write(paragraph)

# Explicit safe source and concise aggregate additions; no raw models/curves/coefficients.
approved=read(R/'PUBLICATION_APPROVED_SOURCE_FILES.json');paths={x['path']:x for x in approved}
extra=['reviews/close_groupsort_and_cherry.py','reviews/WHOLE_FUNCTION_GROUPSORT_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/POSTERIOR_MIGRATION_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/GROUPSORT_ACTUAL_VALIDATED_COMPACT.json','reviews/CHERRY_ACTUAL_VALIDATED_COMPACT.json','reviews/FUNCTION_TRAIN_COLD_RECOVERY_ROOT_REVIEW.json','reviews/FUNCTION_TRAIN_ROWORDER_FORENSIC_ROOT_REVIEW.json','reviews/finalize_information_candidate.py','reviews/prepare_export_and_zero_fit_gates.py','reviews/record_candidate_and_recent_results.py','reviews/function_train_roworder_forensic/run.py','reviews/function_train_roworder_forensic/PROTOCOL.json','releases/information_candidate/run_information_candidate.py','releases/information_candidate/run_cold_export_v2.py','releases/information_candidate/warm_sharpness.py','releases/information_candidate/sharpness.py','releases/information_candidate/deployment_scope.py','releases/information_candidate/PREDECLARED_PROTOCOL.json','releases/information_candidate/FINAL_REVIEW.json','releases/information_candidate/REFERENCE_COLD_VERIFICATION.json','releases/information_candidate/READ_ME.txt','releases/information_candidate/HISTORY_CONTENT_DEDUP.json','releases/information_candidate/EXPORT_REPAIR_ROOT_GATE.json']
for p in extra:paths[p]=dict(path=p,sha256=sha(R/p))
put(R/'PUBLICATION_APPROVED_SOURCE_FILES.json',list(paths.values()))
print(json.dumps(dict(candidate=final['candidate'],manual_ready=True,forensic_max_error=5.684341886080802e-14,transitions_inner=curves['selection']['best_inner_min'],paired_complete=False),ensure_ascii=False))
