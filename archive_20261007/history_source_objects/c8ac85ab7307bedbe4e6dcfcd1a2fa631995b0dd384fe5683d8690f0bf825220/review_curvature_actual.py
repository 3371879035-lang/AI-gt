"""Close the actual matched curvature pair without outer reward."""
from pathlib import Path
import sys,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
S=ROOT/'model_dream/open_frontier_C';E=S/'actual_engineering'
r=read(E/'REPORT.json');c=read(E/'COMPACT.json');assert c['report_sha256']==sha(E/'REPORT.json')
assert not r['outer_targets_decoded'] and not r['outer_scored'] and r['total_executed_epochs']==520
assert all(sha(Path(p))==h for p,h in r['input_hashes'].items())
assert sha(S/'physical_curvature.py')==r['module_sha256'] and sha(E/'run.py')==r['helper_sha256']
arms={}
for arm,v in r['arms'].items():
    q=read(E/(arm+'_CURVES.json'));assert sha(E/(arm+'_CURVES.json'))==v['curves_sha256']
    e=v['selected_settings']['epochs'];assert len(q['refit'])==e+1
    assert math.isclose(min(z['selection_time_mae_min'] for z in q['selection']),v['selected_time_mae_min'],abs_tol=1e-12)
    assert v['Iron_bitwise_exact_parent'] and v['parent_Time_numerically_unused'] and v['same_cold_bitwise'] and v['fresh_cold_bitwise']
    for stage in ('selection','refit'):
        shape=v['shape_'+stage];assert shape['initial_head_RMS']==0 and shape['penalty_fd_error']<1e-10 and shape['penalty_parameter_gradient_norm']>0
        assert all(z>0 for z in shape['parameter_L2_motion'].values())
    arms[arm]=dict(selected_epoch=e,selected_inner_min=v['selected_time_mae_min'],selection_initial_fit_min=q['selection'][0]['fit_time_mae_min'],selection_final_fit_min=q['selection'][-1]['fit_time_mae_min'],selection_final_inner_min=q['selection'][-1]['selection_time_mae_min'],refit_final_fit_min=q['refit'][-1]['fit_time_mae_min'],selected_curvature_energy=v['shape_selection']['actual_curvature_energy'],curves_sha256=v['curves_sha256'])
assert r['arms']['risk_only']['shape_selection']['initial_state_sha256']==r['arms']['curvature']['shape_selection']['initial_state_sha256']
review=dict(status='ROOT_REVIEWED_COMPLETE_DEV0_INTERNAL_PAIR',event_id='MODEL_PHYSICAL_CURVATURE_INTERNAL_PAIR',family='MODEL_DREAM_PHYSICAL_CURVATURE',problem_id='P2',time=now(),actual_fits=4,actual_epochs=520,metric_scope='internal_selection_only',outer_scored=False,complete_internal_pair=True,complete_formal_family=False,policy_numeric_reward_emitted=False,root_read_source_all_selection_refit_curves_and_full_actual_report=True,source_sha256=r['module_sha256'],report_sha256=sha(E/'REPORT.json'),source_gate_sha256=r['source_gate_sha256'],arms=arms,parent_inner_min=r['selection_W07_time_mae_min'],internal_treatment_gain_min=arms['risk_only']['selected_inner_min']-arms['curvature']['selected_inner_min'],decision='STOP_CURRENT_COLD_CURVATURE_RECIPE',candidate=False,diagnosis='Both train substantially but internal MAE remains6.774min against4.990min W07. Curvature control difference is only0.00005025min at one reused internal split; no robust gain established. Actual nonzero penalty gradients, matched initial state, parameter motion, full520epochs and independent cold replay pass. Fit continues improving while late inner oscillates above best; current regularizer does not close this gap. This does not prove all smooth models fail or an irreducible noise floor.',official_feedback_used=False,development_reused=True)
p=ROOT/'reviews/PHYSICAL_CURVATURE_ROOT_ENGINEERING_RESULT_REVIEW.json';put(p,review)
l=read(ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json',[])
if not any(z['event_id']==review['event_id'] for z in l):
    l.append(dict(event_id=review['event_id'],family=review['family'],problem_id='P2',family_complete=False,complete_internal_pair=True,metric_scope='internal_selection_only',root_review_sha256=sha(p),policy_reward_emitted=False,outer_scored=False,time=now()));put(ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json',l)
print(dict(status=review['status'],internal_treatment_gain_min=review['internal_treatment_gain_min']))
