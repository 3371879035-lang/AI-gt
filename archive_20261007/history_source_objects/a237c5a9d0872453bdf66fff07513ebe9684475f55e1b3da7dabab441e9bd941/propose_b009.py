"""Broaden beyond neural PC: local noise, honest trees, symbolic sparse law, Iron."""
import copy
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import runner,policy

ROOT=Path(__file__).resolve().parent


def main():
    f=policy.write_feedback(ROOT);candidates={c['experiment_id']:c for c in f['completed_candidates']}
    rows=[runner.read(p) for p in sorted((ROOT/'results').glob('B008*.json'))]
    assert len(rows)==36
    maximum=0.;curves=[]
    for r in rows:
        assert r['protocol_valid'] and r['status']=='completed'
        with np.load(r['predictions_path'],allow_pickle=False) as z:
            for k,pred in [('test',z['pred']),('parent_test',z['parent'])]:
                w=float(np.abs(z['truth'][:,1]-pred[:,1]).sum()/np.abs(z['truth'][:,1]).sum())
                maximum=max(maximum,abs(w-r['metrics'][k]))
            assert np.array_equal(z['pred'][:,0],z['parent'][:,0])
        if r['experiment_id']=='B008_parent_att3' and r['seed']==26093001 and r['split']=='dev0':
            cs=runner.read(r['curves_path'])['selection']
            curves.append({'path':r['curves_path'],'sha':runner.sha(r['curves_path']),
                'first':cs[0],'best':min(cs,key=lambda x:x['selection_objective']),'last':cs[-1]})
    assert maximum<1e-12
    current=[c for c in candidates.values() if c['experiment_id'].startswith('B008')]
    assert len(current)==6 and all(c['complete_seed_count']==2 for c in current)
    review={'batch':'B008','reviewed_at':datetime.now(timezone.utc).isoformat(),
        'fold_results_recomputed':36,'metric_recompute_max_error':maximum,
        'results':[{'experiment':c['experiment_id'],'paired_gain':c['mean_fold_gain'],
                    'metrics':c['mean_fold_metrics'],'seed_gains':[s['mean_fold_gain'] for s in c['seed_runs']],
                    'source_hash':c['source_hash']} for c in current],
        'curves':curves,'finding':'Parent-only calibration selects exact baseline. Other parent-conditioned linear/PC/Attention recipes remain mean negative. Better inner selection and train fit did not transfer to outer folds.',
        'decision':'Do not deepen the B008 residual architecture. Open three non-neural mechanisms and an Iron-specific line.',
        'official_comparison':False,'confirmation_used':False}
    runner.save(ROOT/'REVIEW_B008.json',review)
    time_parent=runner.read(ROOT/'proposals/B008.json')['experiments'][0]
    iron_parent=runner.read(ROOT/'proposals/B001.json')['experiments'][0]
    observed=sorted(set(candidates)|{r['experiment_id'] for r in f['partial_candidates']})
    definitions=[
        ('local_time_context','local_residual','context',1,[26093001]),
        ('local_time_physical','local_residual','physical',1,[26093001]),
        ('honest_time','honest_forest','physical',1,[26093001,26093002]),
        ('honest_iron','honest_forest','physical',0,[26093001,26093002]),
        ('local_iron','local_residual','physical',0,[26093001]),
        ('symbolic_time','sparse_symbolic','physical',1,[26093001])]
    experiments=[]
    for order,(name,family,view,index,seeds) in enumerate(definitions,52):
        e=copy.deepcopy(time_parent if index==1 else iron_parent)
        e.update(experiment_id='B009_'+name,entrypoint='alternative_worker.py',family=family,seeds=seeds,
            config={'family':family,'view':view,'target_index':index},
            observed_history_ids=observed,experiment_order=order,priority=1,
            hypothesis='Many trainable neural corrections generalize poorly. Test local residual medians, disjoint structure/estimation forest and constructive sparse raw-Time equations; separately explore Iron against its strong matched fold-local IMQ parent.',
            structural_edit={'local_residual':'Distance-weighted median of honest OOF errors under fixed training-size neighborhood rule.',
                             'honest_forest':'Each tree splits structure learning and leaf median estimation samples; not ordinary forest fitting same labels twice.',
                             'sparse_symbolic':'Greedy finite symbolic dictionary expansion with raw-target LAD coefficients and inner-selected formula size.'}[family],
            claims_scope=('reused_historical_development_same_T2_Time_recipe_not_frozen_output_or_official' if index==1 else
                          'reused_historical_development_same_V16_IMQ_Iron_reference_not_T2_gain_or_official'),
            mechanism_parent_experiment='B008_parent_att3' if index==1 else 'B001_linear')
        experiments.append(e)
    p={'policy_id':'B009_independent_non_neural_and_Iron','parent_policy_id':'B008_parent_conditioned_relative_error',
        'authored_by':'Codex after measured B008 failure and explicit user request to broaden methods',
        'evidence':str(ROOT/'REVIEW_B008.json'),'evidence_sha256':runner.sha(ROOT/'REVIEW_B008.json'),
        'observed_history_ids':observed,
        'policy_mutation':'Allocate genuinely independent estimation mechanisms and a previously unoptimized target rather than expand the same neural search space.',
        'rrsi_edit_history':runner.read(ROOT/'POLICY_EDIT_B008.json')['rrsi_edit_history']+['B009 local error topology, honest estimator, sparse symbolic origin and Iron'],
        'edit_budget':'Three alternative mechanisms, six recipes, eight process jobs, 24 outer fold evaluations; deterministic solvers use one provenance seed.',
        'stall_action':'B008 recipes retired without more seeds or capacity; incomplete B007 Attention controls continue.',
        'critic':'No query labels; sparse depth and correction activation use A/B only; forest direct label allocation is disjoint per tree; Iron uses strong V16 IMQ reference and is never relabelled T2 gain.',
        'pruner':'Negative complete recipes pivot. Exact inherited output is zero gain, not a new improved model.',
        'tests':'15 passed: deployment serialization, query batching, frozen-refit isolation, honest sample allocation, separate Iron/Time boundaries and frozen-worker end-to-end cases.',
        'observed_replay':f['policy_replay'],
        'unknown_rewards':{e['experiment_id']:None for e in experiments},
        'replay_limit':'Observed history only; independent multi-world selection not established; no full paper replication claim.',
        'official_scores_used_for_selection':False}
    runner.save(ROOT/'POLICY_EDIT_B009.json',p)
    proposal={'batch':'B009','authored_by':'Codex from completed B008 evidence and user breadth request',
        'evidence':str(ROOT/'REVIEW_B008.json'),'policy':str(ROOT/'POLICY_EDIT_B009.json'),
        'deterministic_note':'Local medians and sparse equations have one seed; forest has two genuinely different random allocations.',
        'experiments':experiments}
    path=ROOT/'proposals/B009.json'
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    q=runner.queue(path)
    p.update(proposal_sha256=runner.sha(path),frozen_source_hash=q['source_hash'])
    runner.save(ROOT/'POLICY_EDIT_B009.json',p)
    state=runner.read(ROOT/'SUPERVISOR_STATE.json',{})
    done={r['job_id'] for r in rows if runner.read(ROOT/'status'/f"{r['job_id']}.json",{}).get('status')=='completed'}
    state['reviewed_jobs']=sorted(set(state.get('reviewed_jobs',[]))|done)
    state.update(last_action='User-requested independent methods: audited complete B008; froze B009 local/honest/symbolic and separate strong Iron-parent comparisons.',
        last_review_at=datetime.now(timezone.utc).isoformat(),next_review='2026-09-30T18:00:00+08:00')
    runner.save(ROOT/'SUPERVISOR_STATE.json',state);print(q)


if __name__=='__main__':main()
