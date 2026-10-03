"""Recorded paired pilot checks only; no extra fit or target decoding."""
from pathlib import Path
import sys, math
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha
from close_open_frontiers import save

def main():
    s=ROOT/'model_dream/target_balance_frontier';e=s/'actual_engineering'
    gate=read(ROOT/'reviews/CROSS_TARGET_EXCHANGE_SOURCE_ROOT_REVIEW.json')
    assert all(sha(s/n)==h for n,h in gate['source_files'].items())
    assert sha(e/'run.py')==gate['engineering_helper_sha256']
    c=read(e/'COMPACT.json');r=read(e/'REPORT.json')
    assert sha(e/'REPORT.json')==c['report_sha256']
    assert r['actual_fit_calls']==4 and r['total_executed_epochs']==470
    assert r['total_executed_epochs']<=r['budget']['max_total_epochs']==720
    assert not r['outer_targets_decoded'] and not r['outer_scored']
    assert r['min_sampled_available_gib']>=5 and r['CPU_admission']['native_threads']==1
    assert all(sha(Path(n))==h for n,h in r['input_hashes'].items())
    curves={};arms={};epochs=0
    for arm,a in r['arms'].items():
        p=e/(arm+'_CURVES.json');q=curves[arm]=read(p)
        assert sha(p)==a['curves_sha256']
        assert a['both_parent_targets_numerically_unused']
        assert a['same_cold_bitwise'] and a['fresh_cold_bitwise']
        assert not a['terminal_selection_weights_retained']
        n=a['selected_settings']['epochs'];sel=q['selection'];ref=q['refit']
        assert len(ref)==n+1 and max(sel,key=lambda z:z['selection_score'])['epoch']==n
        assert abs(sel[n]['selection_score']-a['selected_metrics']['score'])<1e-12
        assert all(math.isfinite(v) for z in sel+ref for v in z.values() if isinstance(v,(int,float)))
        epochs+=len(sel)-1+len(ref)-1
        for phase in ('selection','refit'):
            d=a['shape_'+phase]
            assert d['fit_rows']==(1100 if phase=='selection' else 1376)
            assert d['physical_exchange_fd_error']<=1e-7+1e-4*d['physical_exchange_gradient_norm']
            assert all(v>0 for v in d['parameter_L2_motion'].values())
            if arm=='private':
                assert d['offdiagonal_exchange_L2']==0 and max(d['cross_target_gradient_norms'])==0
            else:
                assert d['offdiagonal_exchange_L2']>0 and min(d['cross_target_gradient_norms'])>0
        assert not q['selection_diagnostics']['outer_labels_in_fit']
        arms[arm]=dict(selected_epoch=n,selected_metrics=a['selected_metrics'],
            internal_gain_vs_W07_score=a['internal_gain_vs_W07_score'],
            final_fit_iron_t=sel[-1]['fit_iron_mae_t'],final_fit_time_min=sel[-1]['fit_time_mae_min'],
            final_inner_time_min=sel[-1]['selection_time_mae_min'],
            offdiagonal_active=q['selection_diagnostics']['offdiagonal_exchange_nonzero_count'],
            selected_and_ownrefit_activity_verified=True,terminal_weight_activity_not_verified=True,
            same_fresh_cold=True,curves_sha256=sha(p))
    assert epochs==470
    assert curves['private']['selection'][0]==curves['exchange']['selection'][0]
    for phase in ('selection','refit'):
        a,b=[r['arms'][arm]['shape_'+phase] for arm in ('private','exchange')]
        for k in ('initial_state_sha256','initial_task_feature_RMS_first32_fitrows','prep_center_sha256'):
            assert a[k]==b[k]
    matched={str(n):dict(private_score=curves['private']['selection'][n]['selection_score'],
        exchange_score=curves['exchange']['selection'][n]['selection_score'],
        exchange_minus_private=curves['exchange']['selection'][n]['selection_score']-curves['private']['selection'][n]['selection_score']) for n in (104,106)}
    put(ROOT/'reviews/CROSS_TARGET_EXCHANGE_COMPLETE_COMPACT_CURVES.json',
        {arm:{phase:q[phase] for phase in ('selection','refit')} for arm,q in curves.items()})
    return save('CROSS_TARGET_EXCHANGE_ROOT_ENGINEERING_RESULT_REVIEW.json',
        'MODEL_CROSS_TARGET_EXCHANGE_INTERNAL_PAIR','MODEL_DREAM_TARGET_BALANCE_CROSS_STITCH',arms,
        'Four real fits execute470 epochs with identical cold functions and fit-only phase rebuild. Signed channel exchange is active at selected and ownrefit states, not merely nominal multitask supervision. Exchange selected104 improves weak private selected106 by0.03511246 local score; matched104 and106 also positive, but both Iron and Time remain substantially weaker than same-fold W07 (score gaps-1.4233/-1.4584). Fit continues improving while inner plateaus; missing execution or inert cross paths is not the cause. This fixed cold recipe stops without seed/lr/width rescue. No outer scores or candidate; selected-clock contrast alone is not equal-clock evidence, finite pilot does not prove global convergence or reject all target sharing. Terminal selection weights were not saved: do not claim terminal activation or cold replay.',
        dict(source_sha256=sha(s/'cross_target_exchange.py'),helper_sha256=sha(e/'run.py'),report_sha256=sha(e/'REPORT.json'),compact_sha256=sha(e/'COMPACT.json')),
        actual_fits=4,actual_epochs=epochs,matched_clock_differences=matched,
        measured_own_cpu_seconds=r['own_cpu_seconds'],measured_wall_seconds=r['seconds'],
        additional_diagnostic_fits=0,convergence_established=False)

if __name__=='__main__':print(main())
