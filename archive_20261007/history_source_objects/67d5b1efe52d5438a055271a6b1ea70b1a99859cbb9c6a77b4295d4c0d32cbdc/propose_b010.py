"""B007/B009 failure -> training-only paired error control variate supervision."""
import copy
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import runner,policy,composite_parent

ROOT=Path(__file__).resolve().parent


def review_batch(batch,feedback):
    rows=[runner.read(p) for p in sorted((ROOT/'results').glob(batch+'_*.json'))]
    max_error=0.;curves=[]
    for r in rows:
        assert r['status']=='completed' and r['protocol_valid']
        j=0 if r['metrics']['metric_name']=='wmape_iron' else 1
        with np.load(r['predictions_path'],allow_pickle=False) as z:
            for name,pred in [('test',z['pred']),('parent_test',z['parent'])]:
                wm=float(np.abs(z['truth'][:,j]-pred[:,j]).sum()/np.abs(z['truth'][:,j]).sum())
                max_error=max(max_error,abs(wm-r['metrics'][name]))
            assert np.array_equal(z['pred'][:,1-j],z['parent'][:,1-j])
        if r['split']=='dev0' and r['seed']==26093001 and r['experiment_id'] in ('B007_spline_att3','B009_honest_iron','B009_symbolic_time'):
            cs=runner.read(r['curves_path'])
            curves.append({'experiment_id':r['experiment_id'],'path':r['curves_path'],
                'sha256':runner.sha(r['curves_path']),'first':cs['selection'][0],
                'last':cs['selection'][-1],'selected_epoch':r['selected_epochs'],
                'step_ablation':r.get('same_weights_step_ablation',{})})
    assert len(rows)==(36 if batch=='B007' else 24) and max_error<1e-12
    completed=[c for c in feedback['completed_candidates'] if c['experiment_id'].startswith(batch+'_')]
    note=('Every spline neural recipe remains negative; task input geometry alone did not fix generalization.' if batch=='B007' else
          'Local correction defaults to parent, honest Time is nonpositive, sparse raw-Time law underfits. Honest Iron has a very small mean gain with opposing seeds; preserve as exploratory, not a submission recommendation.')
    report={'batch':batch,'reviewed_at':datetime.now(timezone.utc).isoformat(),
        'fold_predictions_recomputed':len(rows),'metric_recompute_max_error':max_error,
        'results':[{'experiment':c['experiment_id'],'metrics':c['mean_fold_metrics'],
            'paired_gain':c['mean_fold_gain'],'seed_gains':[s['mean_fold_gain'] for s in c['seed_runs']],
            'source_hash':c['source_hash'],'parent_id':c['parent_id']} for c in completed],
        'representative_curves':curves,'decision':note,'official_scores_used':False,
        'next_change':'Test training-only cross-target correlated-error supervision; no width/seed/epoch extension of failed recipes.'}
    runner.save(ROOT/('REVIEW_'+batch+'.json'),report)
    return rows


def main():
    f=policy.write_feedback(ROOT)
    reviewed=review_batch('B007',f)+review_batch('B009',f)
    parent=composite_parent.build();observed=sorted(c['experiment_id'] for c in f['completed_candidates'])
    old={e['experiment_id']:e for e in runner.read(ROOT/'proposals/B006.json')['experiments']}
    experiments=[]
    for order,(label,origin) in enumerate([('pc','B006_teacher_basis_pc3'),('attention','B006_teacher_basis_att3')],58):
        for active in (False,True):
            e=copy.deepcopy(old[origin]);e.update(parent)
            e.update(experiment_id='B010_'+label+('_denoised' if active else '_control'),
                observed_history_ids=observed,experiment_order=order*2+int(active),priority=1,
                mechanism_parent_experiment=origin,
                hypothesis='Independent OOF log errors have a shared component. Remove an estimated other-target error from training Time labels while preserving teacher initialization and actual Time validation; inference never receives other-target truth.',
                structural_edit='Training-only control-variate labels versus unchanged-label control; no new architecture capacity.')
            e['config']['paired_denoise']=active;experiments.append(e)
    for order,(index,active) in enumerate([(1,False),(1,True),(0,False),(0,True)],124):
        e=copy.deepcopy(old['B006_teacher_basis_att3']);e.update(parent)
        e.update(experiment_id='B010_component_'+('iron' if index==0 else 'time')+('_denoised' if active else '_control'),
            entrypoint='alternative_worker.py',family='paired_component',seeds=[26093001],
            config={'family':'paired_component','target_index':index,'denoise':active},
            observed_history_ids=observed,experiment_order=order,priority=0,
            mechanism_parent_experiment='B009_honest_iron' if index==0 else 'B006_original_spline_squared',
            hypothesis='Use cross-target OOF error covariance as training supervision, retaining historical spline and IMQ function geometry; compare fixed unchanged-label controls.',
            structural_edit='Fit-only log-label control variate; Time uses PSpline, Iron uses coupled IMQ/PSpline; direct predictions require no query labels.')
        experiments.append(e)
    with np.load(parent['folds'][0]['parent_path'],allow_pickle=False) as z,np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:
        from paired_noise import denoise_targets
        _,signal=denoise_targets(d['y'][z['selection_train_idx']],z['selection_train_oof'],1)
    p={'policy_id':'B010_paired_training_supervision','parent_policy_id':'B009_independent_non_neural_and_Iron',
        'authored_by':'Codex after completed predictions, curve audits and train-only paired error diagnostic',
        'evidence':[str(ROOT/'REVIEW_B007.json'),str(ROOT/'REVIEW_B009.json')],
        'evidence_sha256':{b:runner.sha(ROOT/('REVIEW_'+b+'.json')) for b in ('B007','B009')},
        'observed_history_ids':observed,'training_only_diagnostic':signal,
        'policy_mutation':'Switch the learning signal: error control variates from paired training targets, instead of another capacity or generic regressor increase.',
        'rrsi_edit_history':runner.read(ROOT/'POLICY_EDIT_B009.json')['rrsi_edit_history']+['B010 paired-target OOF-error label control variates'],
        'edit_budget':'One supervision change; eight recipes with explicit off/on controls, twelve jobs, 36 fold fits. Analytic recipes deterministic one seed; neural pairs use two.',
        'stall_action':'Retire spline attention input, local residual and sparse-law recipes without parameter sweeps; preserve tiny honest-Iron result as uncertain evidence.',
        'critic':'Residual correlation may reflect model misspecification rather than removable noise. Estimate coefficients from fit labels and honest OOF parents only; query paths never run label transform; true selection labels remain unchanged.',
        'parent_comparison':'Composite inherits exact cached T2 Time and V16-reference Iron at identical nested indices. Iron gains are component-reference gains, not official or bitwise-frozen T2 gains.',
        'pruner':'All new rewards unknown. Reject negative paired mechanisms; do not promote denoising on reduced training variance alone.',
        'observed_replay':f['policy_replay'],'multi_world_limit':f['multi_world_policy_selection'],
        'unknown_rewards':{e['experiment_id']:None for e in experiments},
        'tests':'18 passed: source-function controls, serialization, query batch consistency, disabled exact labels, selection-label isolation, worker integration.',
        'official_scores_used_for_selection':False}
    runner.save(ROOT/'POLICY_EDIT_B010.json',p)
    proposal={'batch':'B010','authored_by':'Codex after real B007/B009 evidence',
        'policy':str(ROOT/'POLICY_EDIT_B010.json'),'data_boundary':'Fit labels only; no inference true Iron/Time, no test label extraction.',
        'experiments':experiments}
    path=ROOT/'proposals/B010.json'
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    q=runner.queue(path);p.update(proposal_sha256=runner.sha(path),frozen_source_hash=q['source_hash'])
    runner.save(ROOT/'POLICY_EDIT_B010.json',p)
    state=runner.read(ROOT/'SUPERVISOR_STATE.json',{})
    state['reviewed_jobs']=sorted(set(state.get('reviewed_jobs',[]))|{r['job_id'] for r in reviewed})
    state.update(last_action='All B007/B009 evidence audited; verified composite parent; tested and froze B010 paired-supervision off/on controls.',
        last_review_at=datetime.now(timezone.utc).isoformat(),next_review='2026-09-30T18:30:00+08:00')
    runner.save(ROOT/'SUPERVISOR_STATE.json',state);print(q)


if __name__=='__main__':main()
