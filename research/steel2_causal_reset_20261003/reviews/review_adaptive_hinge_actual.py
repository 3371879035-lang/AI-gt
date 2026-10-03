"""Root causal review of completed adaptive conditional hinge pilot."""
from pathlib import Path
import sys,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from close_open_frontiers import save
S=ROOT/'model_dream/after_leaf_competition_feedback';E=S/'actual_engineering';C=read(E/'COMPACT/PAIRED.json')
g=read(ROOT/'reviews/ADAPTIVE_HINGE_SOURCE_ROOT_REVIEW.json')
assert all(sha(S/n)==h for n,h in g['source_files'].items()) and all(sha(E/n)==h for n,h in g['actual_engineering_source_files'].items())
assert C['status']=='PAIRED_DEV0_ENGINEERING_PASS_PENDING_ROOT_REVIEW' and C['actual_fits']==4 and not C['outer_scored']
arms={};reports={};calls=epochs=0;max_cert={k:0. for k in ('max_primal_violation','dual_gap_abs','objective_abs_agreement')}
for arm,v in C['arms'].items():
    P=E/'REPORTS'/arm;r=read(P/'REPORT.json');reports[arm]=r
    assert sha(P/'REPORT.json')==v['report_sha256'] and r['source_sha256']==sha(S/'adaptive_hinge.py')
    assert all(r[k] for k in ('same_process_bitwise','fresh_process_bitwise','Iron_bitwise','source_before_after_equal'))
    assert not r['outer_targets_decoded'] and not r['outer_scored']
    assert all(all(v['checks'].values()) for v in r['fit_states'].values())
    assert all(d['positivity_clamp_fraction']==d['maximum_clip_difference_min']==0 for d in r['actual_domains'].values())
    assert all(v['error']<=v['tolerance'] and not v['query_target_used'] for vs in r['actual_frozen_function_FD'].values() for v in vs)
    assert r['min_available_gib']>=5 and read(P/'FRESH_RESOURCE.json')['min_available_gib']>=5
    q=r['selection_curves'];f=r['refit_curves'];clock=r['selected_settings']['epochs']
    assert len(q)==37 and len(f)==clock+1 and q[-1]['epoch']==36 and f[-1]['epoch']==clock
    assert math.isclose(min(z['selection_time_mae_min'] for z in q),r['selected_inner_min'],abs_tol=1e-12)
    for stage in ('selection','refit'):
        d=read(P/(stage+'_curves.json'));records=d['solver_records']
        assert len(records)==r['phase_reports'][stage]['exact_LP_calls'] and len(records)<=349
        assert all(all(v[k]<=2e-7 for k in max_cert) for v in records)
        for k in max_cert:max_cert[k]=max(max_cert[k],max(v[k] for v in records))
    calls+=r['actual_LP_calls'];epochs+=r['actual_structural_epochs']
    selected=next(z for z in q if z['epoch']==clock)
    arms[arm]=dict(selected_settings=r['selected_settings'],parent_inner_min=r['selection_W07_inner_min'],cold_origin_inner_min=r['cold_initial_inner_min'],selected_inner_min=r['selected_inner_min'],selected_fit_min=selected['fit_time_mae_min'],selection_last_forward_fit_min=q[12]['fit_time_mae_min'],selection_last_forward_inner_min=q[12]['selection_time_mae_min'],refit_fit_min=f[-1]['fit_time_mae_min'],selection_interaction_terms=selected['diagnostics']['interaction_terms'],refit_interaction_terms=r['actual_domains']['refit_fit']['interaction_terms'],actual_LP_calls=r['actual_LP_calls'],actual_structural_epochs=r['actual_structural_epochs'],selected_field_names=r['actual_domains']['selection_fit']['used_fields'],all_domains_clamp_zero=True,actual_same_fresh_bitwise=True,report_sha256=sha(P/'REPORT.json'))
assert epochs==106 and calls==1018
assert all(reports['additive']['selection_curves'][i]['fit_time_mae_min']==reports['interaction']['selection_curves'][i]['fit_time_mae_min'] and reports['additive']['selection_curves'][i]['selection_time_mae_min']==reports['interaction']['selection_curves'][i]['selection_time_mae_min'] for i in range(9))
matched={str(i):{a:reports[a]['selection_curves'][i]['selection_time_mae_min'] for a in reports} for i in (8,9,12,25)}
result=save('ADAPTIVE_HINGE_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_ADAPTIVE_HINGE_INTERNAL_PAIR','MODEL_DREAM_ADAPTIVE_CONDITIONAL_HINGE',arms,
    'Actual sparse dictionary growth and deletion work, all1018 fixed-dictionary LP certificates and actual cold/fit-state/served-function checks pass. Both selection paths are identical through8 forward steps. At9, adding conditional quality products changes the treatment: same19-term count and37LP calls gives inner8.55740 versus additive8.88689min. At12, same25-term count/49LP calls gives7.89370 versus9.05043min; treatment contains8 interaction terms. At25, same12 remaining terms/283LP calls gives7.77044 versus9.00314min. These paired stages support useful conditional interactions within this weak cold function, with differing search spaces/active capacity still confounded. Selected recipe comparison7.77044 versus8.88689 is not the matched-clock result. Parent remains4.98994min, neither a candidate. Own refit rebuilt different knots/terms and retained3 interaction terms; no query labels used. Lower selected fit/inner risk is not optimizer convergence, physical causation, or official gain. Fixed pilot stops; mechanism evidence may justify a genuinely different deeper child if independently chosen after historical audit, not depth/term-count/seed/shortlist/penalty sweep.',
    dict(source_sha256=sha(S/'adaptive_hinge.py'),helper_gate_sha256=sha(ROOT/'reviews/ADAPTIVE_HINGE_SOURCE_ROOT_REVIEW.json'),compact_sha256=sha(E/'COMPACT/PAIRED.json')),
    actual_worker_fits=4,actual_structural_transitions=epochs,actual_LP_calls=calls,
    all_solver_certificate_maxima=max_cert,matched_structure_stage_inner_min=matched,
    equal_active_capacity_not_proven=True,full_author_reproduction=False,
    fixed_recipe_stopped=True,distinct_mechanism_deepening_eligible=True)
print(result)
