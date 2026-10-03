"""Parse every recorded sweep without decoding targets or fitting models."""
from pathlib import Path
import sys,math
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha
from close_open_frontiers import save

def main():
    s=ROOT/'model_dream/after_cross_target_exchange_feedback';e=s/'actual_engineering'
    g=read(ROOT/'reviews/BAYESIAN_PARTITION_SOURCE_ROOT_REVIEW.json')
    assert all(sha(s/n)==h for n,h in g['source_files'].items())
    c=read(e/'COMPACT.json');r=read(e/'REPORT.json')
    assert sha(e/'REPORT.json')==c['report_sha256']
    assert r['actual_fit_calls']==4 and r['total_executed_epochs']==545<=640
    assert all(sha(Path(n))==h for n,h in r['input_hashes'].items())
    assert not r['outer_targets_decoded'] and not r['outer_scored']
    assert r['min_sampled_available_gib']>=5 and r['CPU_admission']['native_threads']==1
    curves={};arms={};epochs=0;representatives={}
    for arm,a in r['arms'].items():
        p=e/(arm+'_CURVES.json');q=curves[arm]=read(p)
        assert sha(p)==a['curves_sha256']
        assert a['parent_Iron_numerically_unused'] and a['parent_Time_bitwise_copied']
        assert a['same_cold_bitwise'] and a['fresh_cold_bitwise']
        assert read(e/(arm+'_COLD_PROCESS.json'))['returncode']==0
        # Full NPZ/NPY predictions remain private; compare saved file digests.
        assert sha(e/arm/'prediction.npy')==sha(e/arm/'fresh.npy')
        selected=a['selected_settings']['epochs'];sel=q['selection'];ref=q['refit']
        assert len(sel)==161 and len(ref)==selected+1
        eligible=[z for z in sel if z['posterior_clock_eligible']]
        assert min(eligible,key=lambda z:z['selection_iron_mae_t'])['epoch']==selected
        assert sel[selected]['selection_iron_mae_t']==a['selected_metrics']['iron_mae_t']
        for z in sel+ref:
            assert all(math.isfinite(v) for v in z.values() if isinstance(v,(int,float)))
        assert all(z['selection_time_mae_min']==r['selection_W07_metrics']['time_mae_min'] for z in eligible)
        assert q['selection_diagnostics']['selection_labels_only_clock']
        assert not q['selection_diagnostics']['parent_Iron_used']
        assert not q['selection_diagnostics']['query_X_used_in_posterior']
        d=q['selection_diagnostics']
        if arm=='frozen_partition':
            assert d['accepted_after_burn_in']==0 and d['burn_topology_sha256']==d['terminal_topology_sha256']
        else:assert d['accepted_after_burn_in']>0
        epochs+=len(sel)-1+len(ref)-1
        arms[arm]=dict(selected_epoch=selected,selected_metrics=a['selected_metrics'],internal_gain_vs_W07_score=a['internal_gain_vs_W07_score'],
            selected_ownrefit_cold_verified=True,terminal_selection_coefficients_retained=False,
            accepted_after_burn_in=d['accepted_after_burn_in'],final_fit_iron_t=sel[-1]['fit_iron_mae_t'],final_inner_iron_t=sel[-1]['selection_iron_mae_t'],
            refit_final_fit_iron_t=ref[-1]['fit_iron_mae_t'],curves_sha256=sha(p))
        fields=('epoch','retained_draws','accepted_topology_steps','chain_fit_iron_mae_t','fit_iron_mae_t','selection_iron_mae_t','selection_time_mae_min')
        representatives[arm]={phase:[{k:z[k] for k in fields if k in z} for z in q[phase] if z['epoch'] in (0,40,65,80,120,160)] for phase in ('selection','refit')}
    assert epochs==545
    assert curves['frozen_partition']['selection'][:41]==curves['moving_partition']['selection'][:41]
    matched={str(n):dict(frozen_iron_t=curves['frozen_partition']['selection'][n]['selection_iron_mae_t'],
        moving_iron_t=curves['moving_partition']['selection'][n]['selection_iron_mae_t'],
        moving_minus_frozen_score=curves['moving_partition']['selection'][n]['selection_score']-curves['frozen_partition']['selection'][n]['selection_score']) for n in (40,65,80,120,160)}
    put(ROOT/'reviews/BAYESIAN_PARTITION_COMPACT_CURVES.json',representatives)
    return save('BAYESIAN_PARTITION_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_BAYESIAN_PARTITION_INTERNAL_PAIR','MODEL_DREAM_IRON_BAYESIAN_PARTITION_INTEGRATION',arms,
        'Four real fits complete545 backfitting sweeps. Both arms reproduce identical first40sweep trajectories; control has no accepted later topology moves, learned arm has actual accepted moves. Continuing topology integration improves matched-clock Iron MAE as well as selected-clock control, but selected27.207t remains weaker than same-fold W07 20.112t; Time is exact parent copy. Learned arm selects terminal160 and its latter inner trajectory still decreases: this finite cap is not convergence evidence or proof that posterior learning is exhausted. Fixed pilot supplies mechanism progress within a weak cold function, no candidate or official gain. Feed the complete recorded graph and feedback to the independent model to decide substantive depth/representation/supervision, not automatic seed/depth/clock rescue. Gaussian physical-L1 mismatch, empiricalBayes and reused development remain limits. Cold evidence verifies selected and ownrefit only; terminal coefficients and fresh-child exact identities were not retained.',
        dict(source_sha256=sha(s/'bayesian_partition.py'),helper_sha256=sha(e/'run.py'),report_sha256=sha(e/'REPORT.json'),compact_sha256=sha(e/'COMPACT.json')),
        actual_fits=4,actual_backfit_sweeps=epochs,matched_clock_differences=matched,first40sweep_exact_recorded_prefix=True,
        measured_own_cpu_seconds=r['own_cpu_seconds'],measured_wall_seconds=r['seconds'],additional_diagnostic_fits=0,convergence_established=False)

if __name__=='__main__':print(main())
