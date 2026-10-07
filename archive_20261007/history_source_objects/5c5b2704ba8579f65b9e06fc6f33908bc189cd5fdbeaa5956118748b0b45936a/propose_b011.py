"""B010 negative supervision feedback -> learned predictive covariate and MAE alignment."""
import copy
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import runner,policy,composite_parent

ROOT=Path(__file__).resolve().parent


def main():
    f=policy.write_feedback(ROOT)
    rows=[runner.read(p) for p in sorted((ROOT/'results').glob('B010_*.json'))]
    max_error=0.;curves=[]
    for r in rows:
        assert r['protocol_valid'] and r['status']=='completed'
        j=0 if r['metrics']['metric_name']=='wmape_iron' else 1
        with np.load(r['predictions_path'],allow_pickle=False) as z:
            for key,pred in [('test',z['pred']),('parent_test',z['parent'])]:
                wm=float(np.abs(z['truth'][:,j]-pred[:,j]).sum()/np.abs(z['truth'][:,j]).sum())
                max_error=max(max_error,abs(wm-r['metrics'][key]))
            assert np.array_equal(z['pred'][:,1-j],z['parent'][:,1-j])
        if r['experiment_id']=='B010_pc_denoised' and r['seed']==26093001 and r['split']=='dev0':
            cs=runner.read(r['curves_path'])['selection']
            curves.append({'path':r['curves_path'],'sha256':runner.sha(r['curves_path']),
                'first':cs[0],'last':cs[-1],'best':min(cs,key=lambda x:x['selection_objective']),
                'noise_manifest':r['training_label_noise_transform']})
    assert len(rows)>=24 and max_error<1e-12
    complete=[c for c in f['completed_candidates'] if c['experiment_id'].startswith('B010_')]
    done={r['job_id'] for r in rows if runner.read(ROOT/'status'/f"{r['job_id']}.json",{}).get('status')=='completed'}
    review={'batch':'B010','reviewed_at':datetime.now(timezone.utc).isoformat(),
        'status':'incremental review; unfinished Attention controls continue',
        'fold_results_recomputed':len(rows),'metric_recompute_max_error':max_error,
        'complete_results':[{'experiment':c['experiment_id'],'seed_count':c['complete_seed_count'],
            'paired_gain':c['mean_fold_gain'],'metrics':c['mean_fold_metrics'],'source_hash':c['source_hash']} for c in complete],
        'representative_curves':curves,
        'findings':['Analytic Time denoising worsens the same function control and T2 comparator.',
                    'Iron denoising is slightly negative; unchanged Iron control reproduces parent exactly.',
                    'PC denoising has a small benefit over its own control, but remains far worse than matched T2.',
                    'Error correlation alone does not justify treating the shared component as removable noise.'],
        'decision':'Retire completed nonpositive label-transform recipes. Keep actual labels and learn cross-target prediction use; also test loss aligned with physical Time MAE on unchanged spline geometry.',
        'official_scores_used':False,'confirmation_used':False}
    runner.save(ROOT/'REVIEW_B010_PARTIAL.json',review)
    parent=composite_parent.build()
    observed=sorted({c['experiment_id'] for c in f['completed_candidates']}|{c['experiment_id'] for c in f['partial_candidates']})
    template=runner.read(ROOT/'proposals/B010.json')['experiments'][-1]
    experiments=[]
    for order,(index,enabled) in enumerate([(1,False),(1,True),(0,False),(0,True)],128):
        e=copy.deepcopy(template);e.update(parent)
        e.update(experiment_id='B011_conditional_'+('iron' if index==0 else 'time')+('_on' if enabled else '_off'),
            config={'family':'conditional_component','target_index':index,'context_enabled':enabled},
            family='conditional_component',entrypoint='alternative_worker.py',seeds=[26093001],
            observed_history_ids=observed,experiment_order=order,priority=1,
            mechanism_parent_experiment='B010_component_iron_denoised' if index==0 else 'B010_component_time_denoised',
            hypothesis='Rather than subtract another training target error, fit one learned coefficient for its honest model prediction on top of the known spline/IMQ function geometry, retaining original labels.',
            structural_edit='Historical basis plus cross-target OOF predicted input; exact same-design off/on context control, one fixed ridge coefficient.')
        experiments.append(e)
    for order,loss in enumerate(('squared','physical_lad'),132):
        e=copy.deepcopy(template);e.update(parent)
        e.update(experiment_id='B011_original_spline_'+loss,
            config={'family':'robust_log_spline','loss':loss},family='robust_log_spline',
            entrypoint='alternative_worker.py',seeds=[26093001],observed_history_ids=observed,
            experiment_order=order,priority=1,mechanism_parent_experiment='B010_component_time_control',
            hypothesis='Original Time spline and roughness geometry are useful but log-squared training differs from physical absolute-error scoring. Fit train-Time-weighted smooth log-LAD while preserving all basis and penalty constants.',
            structural_edit='Weighted smooth LAD IRLS on unchanged original spline; no orthogonalization or target-noise subtraction; inner validation selects iteration by actual Time WMAPE.')
        experiments.append(e)
    p={'policy_id':'B011_ground_truth_conditional_structure_and_loss','parent_policy_id':'B010_paired_training_supervision',
        'authored_by':'Codex from actual completed B010 feedback, controls and curve audit',
        'evidence':str(ROOT/'REVIEW_B010_PARTIAL.json'),'evidence_sha256':runner.sha(ROOT/'REVIEW_B010_PARTIAL.json'),
        'observed_history_ids':observed,
        'rrsi_edit_history':runner.read(ROOT/'POLICY_EDIT_B010.json')['rrsi_edit_history']+['B011 unchanged truth + learned predicted-target covariate; original-geometry MAE-aligned fitting'],
        'policy_mutation':'Replace hard training-label subtraction by learnable prediction coupling; separately change fitting objective without changing successful feature geometry.',
        'edit_budget':'Two meaningful mechanisms with controls; six deterministic jobs, 18 outer folds; no coefficient/width/depth grid.',
        'stall_action':'No further label-denoising coefficient sweeps. Unfinished Attention remains running; any next neural origin needs a different model or signal.',
        'critic':'OOF context from fit rows only; off/on controls isolate prediction input. Weighted log-LAD approximates physical MAE, so actual inner/outer WMAPE decides; improved training objective alone cannot promote.',
        'pruner':'Retire complete nonpositive recipes without extra blind seeds; keep unknown outcomes null.',
        'observed_replay':f['policy_replay'],'multi_world_limit':f['multi_world_policy_selection'],
        'unknown_rewards':{e['experiment_id']:None for e in experiments},
        'tests':'Source component controls, context on/off and serialization, weighted-LAD objective decrease, worker integration; measured result recorded before launch.',
        'official_scores_used_for_selection':False}
    runner.save(ROOT/'POLICY_EDIT_B011.json',p)
    proposal={'batch':'B011','authored_by':'Codex after negative B010 completed feedback',
        'evidence':str(ROOT/'REVIEW_B010_PARTIAL.json'),'policy':str(ROOT/'POLICY_EDIT_B011.json'),
        'experiments':experiments}
    path=ROOT/'proposals/B011.json'
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    q=runner.queue(path);p.update(proposal_sha256=runner.sha(path),frozen_source_hash=q['source_hash'])
    runner.save(ROOT/'POLICY_EDIT_B011.json',p)
    state=runner.read(ROOT/'SUPERVISOR_STATE.json',{})
    state['reviewed_jobs']=sorted(set(state.get('reviewed_jobs',[]))|done)
    state.update(last_action='Audited completed B010 failures; froze B011 original-label conditional structure and original-geometry physical-loss routes, leaving unfinished Attention intact.',
        last_review_at=datetime.now(timezone.utc).isoformat(),next_review='2026-09-30T19:00:00+08:00')
    runner.save(ROOT/'SUPERVISOR_STATE.json',state);print(q)


if __name__=='__main__':main()
