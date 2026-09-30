"""B007 evidence -> predicted-parent context and relative-error learning."""
import copy
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import runner,policy

ROOT=Path(__file__).resolve().parent


def main():
    feedback=policy.write_feedback(ROOT)
    allrows=[runner.read(p) for p in sorted((ROOT/'results').glob('B007*.json'))]
    maximum_error=0.;curves=[]
    for r in allrows:
        assert r['status']=='completed' and r['protocol_valid']
        with np.load(r['predictions_path'],allow_pickle=False) as z:
            for name,pred in [('test',z['pred']),('parent_test',z['parent'])]:
                wm=float(np.abs(z['truth'][:,1]-pred[:,1]).sum()/np.abs(z['truth'][:,1]).sum())
                maximum_error=max(maximum_error,abs(wm-r['metrics'][name]))
            assert np.array_equal(z['pred'][:,0],z['parent'][:,0])
        if r['split']=='dev0' and r['seed']==26093001 and r['experiment_id'] in ('B007_spline_pc3','B007_spline_att3_rate'):
            c=runner.read(r['curves_path'])
            curves.append({'experiment':r['experiment_id'],'curve_path':r['curves_path'],
                'curve_sha256':runner.sha(r['curves_path']),'teacher_first':c['distill_selection'][0],
                'teacher_best':min(c['distill_selection'],key=lambda x:x['teacher_selection_normalized_mse']),
                'teacher_last':c['distill_selection'][-1],'label_first':c['selection'][0],
                'label_best':min(c['selection'],key=lambda x:x['selection_objective']),
                'label_last':c['selection'][-1],'selected_epoch':r['selected_epochs'],
                'same_checkpoint_steps':r['same_weights_step_ablation']})
    assert maximum_error<1e-12
    completed=[c for c in feedback['completed_candidates'] if c['experiment_id'].startswith('B007')]
    retired=[c['experiment_id'] for c in completed if c['mean_fold_gain']<=0 and c['complete_seed_count']>=2]
    review={'reviewed_at':datetime.now(timezone.utc).isoformat(),'batch':'B007',
        'status':'partial review; ongoing controls not treated as failures',
        'independently_recomputed_fold_results':len(allrows),'metric_recompute_max_error':maximum_error,
        'complete_candidates':[{'experiment_id':c['experiment_id'],'seeds':c['seeds'],
            'mean_metrics':c['mean_fold_metrics'],'paired_gain':c['mean_fold_gain'],
            'source_hash':c['source_hash']} for c in completed],
        'representative_curves':curves,'retired_recipes':retired,
        'finding':'Spline-block neural representation generalizes worse despite improved train fit; auxiliary rate branch is also negative. Do not enlarge these models.',
        'ongoing_branch_decision':'Let incomplete Attention controls finish; no cancellation based on other recipe results.',
        'next_hypothesis':'Prior residual networks do not explicitly observe the parent solution. Predict log-relative error conditioned on honest parent predictions, preserving its nonlinear solution and using physical Time MAE.',
        'official_used':False,'confirmation_used':False}
    runner.save(ROOT/'REVIEW_B007_PARTIAL.json',review)
    prior={e['experiment_id']:e for e in runner.read(ROOT/'proposals/B004.json')['experiments']}
    observed=sorted({c['experiment_id'] for c in feedback['completed_candidates']}|{r['experiment_id'] for r in allrows})
    definitions=[('calibration','linear',False,0,True),('linear_fields','linear',False,0,False),
                 ('pc0','predictive_coding',False,0,False),('pc3','predictive_coding',False,3,False),
                 ('att0','group_attention_pc',True,0,False),('att3','group_attention_pc',True,3,False)]
    experiments=[]
    for order,(name,family,att,steps,only) in enumerate(definitions,46):
        origin='B004_T2_full_att_control' if att else 'B004_T2_full_pc_control'
        e=copy.deepcopy(prior[origin]);e['experiment_id']='B008_parent_'+name
        e['family']=family
        e['config'].update(family=family,group_attention=att,pc_steps=steps,dim=8,hidden=0,
            raw_skip=False,learning_role='log_time_ratio',input_view='parent_context',context_only=only,
            residual_offset='zero',evaluate_epoch_zero=True,aux_weight=0.)
        e.update(observed_history_ids=observed,experiment_order=order,priority=1,
            mechanism_parent_experiment=origin,
            hypothesis='Repeated full target students approximate T2 poorly and raw residual models lack parent context. Learn relative Time error using OOF predicted Time/Iron/rate plus observed fields, with matched low-capacity calibration and PC/Attention controls.',
            structural_edit='Parent-context token group from honest predictions; zero-initialized multiplicative log-Time correction optimized by actual raw-Time MAE.')
        experiments.append(e)
    p={'policy_id':'B008_parent_conditioned_relative_error','parent_policy_id':'B007_spline_geometry_and_rate_structure',
        'authored_by':'Codex from actual B007 completed results and curves',
        'observed_history_ids':observed,'evidence':str(ROOT/'REVIEW_B007_PARTIAL.json'),
        'evidence_sha256':runner.sha(ROOT/'REVIEW_B007_PARTIAL.json'),
        'rrsi_edit_history':runner.read(ROOT/'POLICY_EDIT_B007.json')['rrsi_edit_history']+['B008 parent conditioning and log relative-error correction'],
        'policy_mutation':'Leave lossy complete-target imitation; make the parent prediction an explicit input and start exactly at its solution.',
        'edit_budget':'One coupled input/objective origin change; six controlled recipes, two seeds each, 36 outer folds.',
        'stall_action':'Retire completed nonpositive spline neural and rate recipes. Do not widen them. Incomplete Attention controls continue.',
        'critic':'Independent OOF parent predictions must match fitting rows; inference context consists only of model predictions, never query labels. Epoch chosen inside A/B only; exact zero baseline and positive multiplicative output.',
        'pruner':'Do not expand a nonpositive family merely on train fit; prompt subsequent structural pivot.',
        'observed_replay':feedback['policy_replay'],'unknown_rewards':{e['experiment_id']:None for e in experiments},
        'multi_world_limit':'Only observed branch replay on reused history; no independent-world policy superiority claim.',
        'tests':'Parent-context serialization/query independence, exact zero-parent output, physical correction reload, and regression model/worker tests.',
        'official_scores_used_for_selection':False}
    runner.save(ROOT/'POLICY_EDIT_B008.json',p)
    proposal={'batch':'B008','authored_by':'Codex after B007 overfit and parent representation evidence',
        'evidence':str(ROOT/'REVIEW_B007_PARTIAL.json'),'policy':str(ROOT/'POLICY_EDIT_B008.json'),
        'data_boundary':'Official train labels only; parent context honest independently cross-fitted during fit; no query labels or official score selection.',
        'experiments':experiments}
    path=ROOT/'proposals/B008.json'
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    q=runner.queue(path)
    p.update(proposal_sha256=runner.sha(path),frozen_source_hash=q['source_hash'])
    runner.save(ROOT/'POLICY_EDIT_B008.json',p)
    completed_jobs={r['job_id'] for r in allrows if runner.read(ROOT/'status'/f"{r['job_id']}.json",{}).get('status')=='completed'}
    state=runner.read(ROOT/'SUPERVISOR_STATE.json',{})
    state['reviewed_jobs']=sorted(set(state.get('reviewed_jobs',[]))|completed_jobs)
    state.update(last_action='Reviewed complete B007 outcomes without cancelling incomplete controls; tested and queued parent-conditioned relative error B008.',
        last_review_at=datetime.now(timezone.utc).isoformat(),next_review='2026-09-30T18:00:00+08:00')
    runner.save(ROOT/'SUPERVISOR_STATE.json',state)
    print(q)


if __name__=='__main__':main()
