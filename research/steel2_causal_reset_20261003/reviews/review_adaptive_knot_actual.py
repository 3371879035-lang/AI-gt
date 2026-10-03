"""Full recorded trajectory review; no fit, deserialization or target decode."""
from pathlib import Path
import sys,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha
from close_open_frontiers import save
def main():
    s=ROOT/'model_dream/after_cubic_depth_feedback';e=s/'actual_engineering';g=read(ROOT/'reviews/ADAPTIVE_KNOT_DEPTH_SOURCE_ROOT_REVIEW.json')
    assert all(sha(s/n)==h for n,h in g['source_files'].items())
    c=read(e/'COMPACT.json');assert c['status']=='ENGINEERING_COMPLETE' and not c['pending']
    old=read(ROOT/'model_dream/after_symbolic_topology_feedback/actual_engineering/PRIVATE/learned_edges/CURVES.json')['selection']
    arms={};curves={};public={};prefix={};updates=0
    for arm,v in c['results'].items():
        a=v['summary'];p=e/'PRIVATE'/arm;q=curves[arm]=read(p/'CURVES.json');r=read(p/'REPORT.json');sel=q['selection'];d=r['selection_diagnostics'];trace=d['knot_transport_trace']
        assert v['exit_code']==0 and all(a[k] for k in ('same_cold_exact','fresh_cold_exact','learned_same_fresh_exact','iron_unchanged','old_warm_prefix_verified'))
        assert all(sha(p/n)==h for n,h in read(p/'MANIFEST.json').items())
        assert len(sel)==1602 and len(q['refit'])==1 and a['selected_epoch']==0
        assert a['minimum_available_gib']>=5 and not a['outer_labels_decoded'] and not a['outer_scored']
        assert a['total_optimizer_updates']==1600 and len(d['total_preclip_gradient_norms'])==1600
        assert a['selection_cap_exhausted'] and not a['selection_stationarity'] and not a['convergence_proved']
        assert all(math.isfinite(z) for row in sel for z in row.values() if isinstance(z,(int,float)))
        assert [z['epoch'] for z in sel]==list(range(1602))
        assert len(old)==122 and all(abs(n['fit_time_mae_min']-o['fit_time_mae_min'])<=1e-10 and abs(n['selection_time_mae_min']-o['selection_time_mae_min'])<=1e-10 for n,o in zip(sel[:122],old))
        prefix[arm]=dict(all_shared_fields_exact=all(all(n[k]==o[k] for k in n.keys()&o.keys()) for n,o in zip(sel[:122],old)),rows=122,numerical_MAE_pass=True)
        assert [t['update'] for t in trace]==list(range(121,1601,200))
        assert all(t['optimizer_spline_moments_reset'] and not t['query_population_used'] and not t['official_targets_used_in_transport'] for t in trace)
        assert all(t[layer]['minimum_knot_gap']>0 for t in trace for layer in ('first','last'))
        if arm=='uniform_transport':assert max(t['fit_Time_jump_max_min'] for t in trace)<1e-10
        else:assert trace[0]['first']['knot_shift_max']>0
        student=min(sel[1:],key=lambda z:z['selection_time_mae_min']);updates+=1600
        arms[arm]=dict(selected_epoch=0,parent_inner_min=a['parent_inner_mae_min'],best_student_epoch=student['epoch'],best_student_inner_min=student['selection_time_mae_min'],last_fit_min=sel[-1]['fit_time_mae_min'],last_inner_min=sel[-1]['selection_time_mae_min'],last200_fit_change=sel[-1]['fit_time_mae_min']-sel[-200]['fit_time_mae_min'],last200_inner_change=sel[-1]['selection_time_mae_min']-sel[-200]['selection_time_mae_min'],maximum_fit_floor_count=max(z.get('fit_floor_count',0) for z in sel),transport_fit_MAE_jumps_min=[t['fit_Time_jump_MAE_min'] for t in trace],same_selected_and_terminal_fresh_cold=True,cap_exhausted=True,convergence_established=False,actual_updates=1600,curve_sha256=sha(p/'CURVES.json'))
        wanted=set(range(0,1602,25))|{0,121,122,student['epoch'],1601}|{t['update']+1 for t in trace}
        public[arm]=dict(sampled_selection=[{k:v for k,v in row.items() if k in ('epoch','optimizer_updates','fit_time_mae_min','selection_time_mae_min','fit_floor_count')} for row in sel if row['epoch'] in wanted],refit=q['refit'],transport=trace,complete_private_curve_sha256=sha(p/'CURVES.json'),sampled_not_full=True)
    assert updates==3200
    assert all(curves['uniform_transport']['selection'][i]==curves['adaptive_transport']['selection'][i] for i in range(122))
    put(ROOT/'reviews/ADAPTIVE_KNOT_DEPTH_COMPACT_CURVES.json',public)
    return save('ADAPTIVE_KNOT_DEPTH_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_ADAPTIVE_KNOT_DEPTH_INTERNAL_PAIR','MODEL_DREAM_ADAPTIVE_KNOT_DEPTH',arms,
        'Both learned KAN arms actually execute1600 updates and8 transports each, both selectedparent0. Best students5.71786 uniform /5.80248 adaptive are still weaker than4.98994 W07. Deep fit risks fall to1.246/.522min while inner errors rise to7.069/7.605min; late200fit improves while inner worsens. Thus this bounded extension supplies genuine overfitting/transfer evidence, not a missing execution or120-clock-only explanation. Adaptive transport is active but first real fit prediction drift0.81574min is substantial, not exact preservation; intervention includes this drift. Neither fit-stationarity criterion is met, cap exhausted, no global convergence/noise-floor claim. Stop this fixed density-relocation continuation; return complete curves to independent model for a materially different causal decision, not seed/clock/lr rescue. All3204selection rows and two ownrefit origins parsed,16 transports read; selectedownrefit and terminal learned cold are distinct. Fit floors zero does not prove every unseen input or query floor-free. No outer labels/scoring or candidate.',
        dict(source_sha256=sha(s/'main.py'),helper_sha256=sha(e/'run.py'),compact_sha256=sha(e/'COMPACT.json')),actual_fits=4,actual_optimizer_updates=3200,additional_diagnostic_fits=0,prefix_comparison=prefix,convergence_established=False)
if __name__=='__main__':print(main())
