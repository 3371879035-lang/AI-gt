"""Close bounded leaf-competition actual pilot, no outer labels/reward."""
from pathlib import Path
import sys,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from close_open_frontiers import save
if __name__=='__main__':
    S=ROOT/'model_dream/after_hodge_feedback';E=S/'actual_engineering';C=read(E/'COMPACT/PAIRED.json');arms={};records={};total=0
    assert C['actual_fits']==4 and not C['outer_scored']
    for arm,v in C['arms'].items():
        R=E/'REPORTS'/arm/'REPORT.json';r=read(R);assert sha(R)==v['report_sha256']
        assert r['same_process_bitwise'] and r['fresh_process_bitwise'] and r['Iron_bitwise'] and not r['outer_targets_decoded'] and not r['outer_scored']
        assert all(all(t['checks'].values()) for t in r['fit_states'].values())
        assert r['min_available_gib']>=5 and r['actual_fits']==2
        e=r['selected_settings']['epochs'];q=r['selection_curves'];f=r['refit_curves'];total+=len(q)-1+e
        assert len(f)==e+1 and math.isclose(min(z['selection_time_mae_min'] for z in q),r['selected_inner_min'],abs_tol=1e-12)
        assert q[-1]['epoch']-e==35 and r['phase_reports']['refit']['fit_rows']==1376
        for t in r['actual_backward_FD'].values():
            assert not t['query_target_used'] and not t['route_FD_claimed']
            for name,z in t['results'].items():assert z['error']<=z.get('tolerance',1e-12)
        assert all(t['positivity_clamp_fraction']==0 and t['active_leaves_per_tree_row_min']==t['active_leaves_per_tree_row_max']==1 for t in r['actual_domains'].values())
        if arm=='uniform':assert all(t['weight_deviation_uniform_mean']==0 for t in r['actual_domains'].values())
        records[arm]=r
        arms[arm]=dict(selected_epoch=e,selection_epochs=q[-1]['epoch'],parent_inner_min=r['selection_W07_inner_min'],selected_inner_min=r['selected_inner_min'],selected_fit_min=q[e]['fit_time_mae_min'],last_inner_min=q[-1]['selection_time_mae_min'],last_fit_min=q[-1]['fit_time_mae_min'],refit_final_fit_min=f[-1]['fit_time_mae_min'],selected_fit_diagnostics=r['actual_domains']['selection_fit'],actual_domains=r['actual_domains'],phase_reports=r['phase_reports'],source_report_sha256=sha(R),same_fresh_cold=True,actual_numeric_contracts_passed=True)
    assert records['uniform']['selection_curves'][0]==records['competition']['selection_curves'][0] and total==368
    same_epoch={str(k):dict(uniform=records['uniform']['selection_curves'][k]['selection_time_mae_min'],competition=records['competition']['selection_curves'][k]['selection_time_mae_min']) for k in (47,82)}
    print(save('LEAF_COMPETITION_ROOT_ENGINEERING_RESULT_REVIEW.json','MODEL_LEAF_COMPETITION_INTERNAL_PAIR','MODEL_DREAM_GRANDE_LEAF_COMPETITION',arms,'Identical random cold function. Competition selected internalMAE5.985895 versusuniform6.248995min, still worse thanmatchingW074.989936min by0.995960. Four fits368epochs and independent learnedmodel cold pass; ownfit reconstruction and exact numeric/surrogate contracts healthy. Active hard splits and contextweights; effective trees57.3/64, no collapse/clamp. Uniform47selected+35stale ends82, competition102+35 ends137; selected difference is whole adaptive recipe, not equal-clock proof. At47 competition6.934660 worse thanuniform6.248995; at82 competition6.099648 better thanuniform6.611348. Later fit continues falling while internal oscillates; not optimizer convergence or universal tree impossibility. Stop current fixed pilot, full model feedback for genuinely distinct representation/supervision/origin, no seed/lr/depth/trees/patience rescue.',dict(source_sha256=sha(S/'leaf_competition.py'),compact_sha256=sha(E/'COMPACT/PAIRED.json'),source_gate_sha256=sha(ROOT/'reviews/LEAF_COMPETITION_SOURCE_ROOT_REVIEW.json')),actual_fits=4,actual_epochs=total,same_epoch_internal_comparison=same_epoch,formal_training_authorized=False))
