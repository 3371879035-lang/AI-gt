"""Close recovered A, complete Hodge and local-RFM internal pairs."""
from pathlib import Path
import sys,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
def save(name,event,family,arms,diagnosis,bindings,**extra):
    p=ROOT/'reviews'/name
    d=dict(status='ROOT_REVIEWED_COMPLETE_DEV0_INTERNAL_PAIR',event_id=event,family=family,problem_id='P2',time=now(),metric_scope='internal_selection_only',complete_internal_pair=True,complete_formal_family=False,outer_scored=False,policy_numeric_reward_emitted=False,root_read_source_and_all_selection_refit_curves=True,arms=arms,diagnosis=diagnosis,bindings=bindings,decision='STOP_CURRENT_FIXED_RECIPE_FEEDBACK_FOR_NEW_CAUSAL_CHOICE',candidate=False,official_feedback_used=False,development_reused=True,**extra);put(p,d)
    l=read(ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json',[])
    if not any(z['event_id']==event for z in l):
        l.append(dict(event_id=event,family=family,problem_id='P2',family_complete=False,complete_internal_pair=True,metric_scope='internal_selection_only',root_review_sha256=sha(p),policy_reward_emitted=False,outer_scored=False,time=now()));put(ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json',l)
    return dict(event=event,status=d['status'])
def a():
    S=ROOT/'model_dream/open_frontier_A';C=read(S/'reporting_repair/COMPACT.json');assert C['new_fits']==C['new_epochs']==0
    assert all(sha(S/n)==h for n,h in read(S/'reporting_repair/FAILURE_BINDINGS.json')['old_files'].items())
    arms={}
    for arm,v in C['results'].items():
        q=read(S/'actual_engineering/PRIVATE'/arm/'CURVES.json');assert v['same_cold_exact'] and v['fresh_cold_exact'] and v['iron_unchanged']
        assert len(q['selection'])==26 and len(q['refit'])==1 and v['selected_epoch']==0
        assert min(z['selection_time_mae_min'] for z in q['selection'])==v['parent_inner_mae_min']
        arms[arm]=dict(selected_epoch=0,parent_inner_min=v['parent_inner_mae_min'],last_fit_min=q['selection'][-1]['fit_time_mae_min'],initial_fit_min=q['selection'][0]['fit_time_mae_min'],last_inner_min=q['selection'][-1]['selection_time_mae_min'],last_displacement_rms=q['selection'][-1]['displacement_standardized_rms'],curves_sha256=sha(S/'actual_engineering/PRIVATE'/arm/'CURVES.json'))
    return save('INPUT_DEFORMATION_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_INPUT_DEFORMATION_INTERNAL_PAIR','MODEL_DREAM_INPUT_DEFORMATION',arms,'Both actual warps are active and fit MAE4.639→4.409min, while every nonzero inner checkpoint is worse than4.990min parent. Final nonlinear5.149 vs tangent5.157min, both select0; no observed benefit. Terminal ndarray reporting failure occurred after learner/persistence completion; recovered with zero new fits. Original minimumRAM/peakRSS and unsaved selection diagnostics remain unknown. Infit component versus OOF parent statistical mismatch persists, but its causal role was not isolated.',dict(source_sha256=sha(S/'main.py'),recovered_compact_sha256=sha(S/'reporting_repair/COMPACT.json'),recovery_helper_sha256=sha(S/'reporting_repair/recover.py')),actual_fits=4,actual_epochs=50,new_recovery_fits=0,old_reporting_failure_preserved=True)
def rfm():
    S=ROOT/'model_dream/open_source_rfm';C=read(S/'actual_engineering/COMPACT.json');arms={}
    assert C['status']=='ENGINEERING_COMPLETE'
    for arm,v in C['results'].items():
        s=v['summary'];assert v['exit_code']==0 and s['same_cold_exact'] and s['fresh_cold_exact'] and s['iron_unchanged'] and s['minimum_available_gib']>=5
        q=read(S/'actual_engineering/PRIVATE'/arm/'CURVES.json');r=read(S/'actual_engineering/PRIVATE'/arm/'REPORT.json')
        assert len(q['selection'])==4 and len(q['refit'])==1 and s['selected_epoch']==0 and sum(r['selection_diagnostics']['leaf_rows'])==1100
        assert r['selection_diagnostics']['leaf_metrics_fit_only'] and not r['selection_diagnostics']['query_labels_in_fit']
        for z in q['selection'][1:]:
            for leaf in z['leaf_updates']:assert leaf['solve']['linear_solve_relative_residual']<1e-7
        arms[arm]=dict(selected_epoch=0,parent_inner_min=s['parent_inner_mae_min'],learned_trajectory_inner_min=[z['selection_time_mae_min'] for z in q['selection'][1:]],learned_trajectory_fit_min=[z['fit_time_mae_min'] for z in q['selection'][1:]],leaf_rows=r['selection_diagnostics']['leaf_rows'],curves_sha256=sha(S/'actual_engineering/PRIVATE'/arm/'CURVES.json'),min_available_gib=s['minimum_available_gib'])
    return save('LOCAL_RFM_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_LOCAL_RFM_INTERNAL_PAIR','MODEL_DREAM_LOCAL_RFM',arms,'Node supervisedAGOP and leaf geometry updates are active; exact solves pass. AGOP learned best inner8.238min vs PCA8.913min, matching parent4.990min. Both selected0. Extremely small in-fit risk0.218/0.233min at first identityleaf solve does not transfer; later metric concentration raises fitrisk and remains weak. Local partition supervision improves the weak cold control but not strong parent. Current fixed recipe stops; this does not reject all xRFM variants or prove a noise floor.',dict(source_sha256=sha(S/'main.py'),helper_v2_sha256=sha(S/'actual_engineering/run_v2.py'),compact_sha256=sha(S/'actual_engineering/COMPACT.json')),actual_fits=4,actual_iterations=6,full_author_reproduction=False)
def hodge():
    S=ROOT/'model_dream/open_frontier_B';E=S/'actual_engineering';C=read(E/'COMPACT/PAIRED.json');arms={};epochs=0
    assert C['actual_fits']==4 and not C['outer_scored']
    for arm,v in C['arms'].items():
        r=read(E/'REPORTS'/arm/'REPORT.json');assert sha(E/'REPORTS'/arm/'REPORT.json')==v['report_sha256']
        assert all(sha(ROOT/n)==h for n,h in r['input_hashes'].items());e=r['selected_settings']['epochs'];q=r['selection_curves'];f=r['refit_curves'];epochs+=len(q)-1+e
        assert len(q)==121 and len(f)==e+1 and math.isclose(min(z['selection_time_mae_min'] for z in q),r['selected_inner_min'],abs_tol=1e-12)
        assert r['same_process_bitwise'] and r['fresh_process_bitwise'] and r['Iron_bitwise'] and all(all(v['checks'].values()) for v in r['stage_state'].values())
        assert all(v['passed'] and not v['query_target_used'] for v in r['actual_backward_FD'].values())
        assert all(v['clamped']==v['floored']==0 for v in r['actual_domains'].values())
        if arm=='potential':assert all(v['served_cycle_max_min']<1e-3 for v in r['actual_domains'].values())
        arms[arm]=dict(selected_epoch=e,parent_inner_min=r['selection_W07_inner_min'],selected_inner_min=r['selected_inner_min'],last_fit_min=q[-1]['fit_time_mae_min'],last_inner_min=q[-1]['selection_time_mae_min'],refit_final_fit_min=f[-1]['fit_time_mae_min'],served_cycle_mean_selection_min=r['actual_domains']['selection_inner']['served_cycle_mean_min'],same_fresh_cold=True,report_sha256=sha(E/'REPORTS'/arm/'REPORT.json'))
    return save('HODGE_POTENTIAL_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_HODGE_POTENTIAL_INTERNAL_PAIR','MODEL_DREAM_HODGE_POTENTIAL',arms,'Hard projection reduces actual served cycle to about1e-6min versus raw25.872min. Tiny internal improvement6.236871→6.232007min does not reach4.989936min W07. Projection is active but cycle alone is not demonstrated main cause. Potential selects budget120 while still decreasing; this fixed pilot does not prove convergence. Same-epoch comparison should distinguish structure from longer selectedrefit, and no additional scientific parameter sweep is authorized here.',dict(source_sha256=sha(S/'hodge_transport.py'),compact_sha256=sha(E/'COMPACT/PAIRED.json')),actual_fits=4,actual_epochs=epochs)
if __name__=='__main__':print([a(),rfm(),hodge()])
