"""Root review of valid inner feedback, excluding prior invalid guard evidence."""
import json,hashlib
from pathlib import Path
from runner import ROOT,read,put,sha,now
from research_policy import prefix_replay
def main():
    folder=ROOT/'service_objective'
    v1=read(folder/'ACTUAL_ENGINEERING_REPORT.json')
    v2=read(folder/'ACTUAL_ENGINEERING_REPORT_V2.json')
    if 'PASS' not in v2['status']:raise ValueError('Actual v2 incomplete')
    selected=v2['arms']['joint']
    zero=v1['arms']['zero']['selection_diagnostics']['selection_zero_MAE']
    own=v1['arms']['own']['selection_diagnostics']['selection_corrected_MAE']
    joint=selected['selection_diagnostics']['selection_corrected_MAE']
    if selected['selected_settings']['stage']!=0 or not (joint>zero and own>zero):raise ValueError('Review expectation changed')
    for record in selected['cold'].values():
        if isinstance(record,dict) and 'bitwise_equal' in record and not record['bitwise_equal']:raise ValueError('Cold drift')
    binding=read(folder/'ACTUAL_STUDENT_SOURCE_BINDING_V2.json')
    # V2 engineering binds its source before execution. Report structure itself
    # is allowed to change only by completing the already-recorded actual run.
    for name,digest in binding.items():
        if sha(folder/name)!=digest:raise ValueError('Actual source changed '+name)
    baseline=read(folder/'ACTUAL_BASELINE_BINDING_REPORT.json')
    checked=0
    for group in baseline['bindings']:
        for key in ('model_artifacts','source_artifacts'):
            for item in group.get(key,[]):
                if sha(item['path'])!=item['sha256']:raise ValueError('Baseline artifact changed')
                checked+=1
    curves=[]
    for stage in ('selection','refit'):
        row=selected[stage+'_curves'][0]
        for c in row['certificates']:
            if not c['converged']:raise ValueError('Uncertified actual solve')
        curves.append(dict(stage=stage,final_C_WMAPE=row['final_C_WMAPE'],penalty=row['penalty'],
            iterations=[c['iterations'] for c in row['certificates']],
            literal_objective=row['optimized_objective'],physical_vs_solved_error=row['actual_vs_solved_C_risk_abs_error'],
            signed_component_nonpositive_counts=row['signed_C_component_nonpositive_counts'],
            final_C_minimum=row['physical_final_C_minimum']))
    report=dict(status='ROOT_REVIEWED_VALID_INTERNAL_NEGATIVE_STOP_CURRENT_RECIPE',time=now(),
        source_files=binding,v1_invalid=read(folder/'ACTUAL_ENGINEERING_ERROR.json')['error'],
        invalid_not_scientific_negative=True,engineering_repair='Only final average physical output positivity; signed expansion components allowed, no clipping/fallback',
        baseline_individual_artifacts_checked=checked,teachers_new_members=76,teacher_retrained_for_v2=False,
        dev0_only=True,dev1_constructed=False,outer_targets_read_or_scored=False,
        inner_Time_MAE=dict(zero=zero,own=own,joint=joint),stage=0,curves=curves,
        cold=selected['cold'],mechanism_conclusion='Exact final-serving loss was solved and matched actual graph. It still overfits common C relative to innerB; loss consistency is necessary but not sufficient.',
        decision='STOP fixed head-JVP/common-A recipe; no formal duplicate, no lambda/rank/seed repeat. Model Dream proposer chooses next mechanism.',
        evidence_bindings={n:sha(folder/n) for n in ('ACTUAL_ENGINEERING_REPORT.json','ACTUAL_ENGINEERING_ERROR.json',
            'ACTUAL_ENGINEERING_REPORT_V2.json','ACTUAL_BASELINE_BINDING_REPORT.json','JOINT_INVALID_DIAGNOSTIC.json')},
        local_only=True,official_score_gain=False,all_dev_reused=True)
    put(ROOT/'reviews/SERVICE_OBJECTIVE_ROOT_V2_REVIEW.json',report)
    ledger=read(ROOT/'REVIEW_LEDGER.json',[])
    event=dict(event_id='RESET_SERVING_INTERNAL_joint_v2',family='same_A_final_mean_physical_LAD',problem_id='P1',
        expected_folds=['dev0'],completed_folds=['dev0'],evidence_valid=True,
        training_matches_serving=True,deployed_prediction_moves=True,mechanism_changed=True,fit_improved=True,
        decision='reject_recipe',metric='inner_Time_MAE_seconds',negative_feedback_scope='Internal selection, no outer evaluation or score reward',
        inner_Time_MAE=dict(zero=zero,own=own,joint=joint),
        rejected_module_sha256=binding['service_model_v2.py'],rejected_config={'arm':'joint'},
        root_review_sha256=sha(ROOT/'reviews/SERVICE_OBJECTIVE_ROOT_V2_REVIEW.json'),local_only=True,time=now())
    if not any(v['event_id']==event['event_id'] for v in ledger):ledger.append(event)
    put(ROOT/'REVIEW_LEDGER.json',ledger);put(ROOT/'POLICY_REPLAY.json',prefix_replay(ledger))
    print(json.dumps(dict(status=report['status'],inner_Time_MAE=report['inner_Time_MAE'],baseline_artifacts=checked),ensure_ascii=False))
if __name__=='__main__':main()
