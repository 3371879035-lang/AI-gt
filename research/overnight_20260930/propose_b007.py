"""Real B006 feedback -> new spline-block representation and rate supervision."""
import copy
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import runner
import policy

ROOT=Path(__file__).resolve().parent


def main():
    feedback=policy.write_feedback(ROOT)
    candidates={c['experiment_id']:c for c in feedback['completed_candidates']}
    teacher_ids=[eid for eid in candidates if eid.startswith('B006_teacher')]
    assert len(teacher_ids)==6
    rows=[];maximum_error=0.;curve_evidence=[]
    for p in sorted((ROOT/'results').glob('B006_teacher*.json')):
        r=runner.read(p);assert r['status']=='completed' and r['protocol_valid']
        with np.load(r['predictions_path'],allow_pickle=False) as z:
            measured=float(np.abs(z['truth'][:,1]-z['pred'][:,1]).sum()/np.abs(z['truth'][:,1]).sum())
            parent=float(np.abs(z['truth'][:,1]-z['parent'][:,1]).sum()/np.abs(z['truth'][:,1]).sum())
            assert np.array_equal(z['pred'][:,0],z['parent'][:,0])
        maximum_error=max(maximum_error,abs(measured-r['metrics']['test']),abs(parent-r['metrics']['parent_test']))
        rows.append(r)
        if r['seed']==26093001 and r['split']=='dev0' and r['experiment_id'] in ('B006_teacher_basis_att3','B006_teacher_basis_pc3'):
            curves=runner.read(r['curves_path']);ds=curves['distill_selection'];ls=curves['selection']
            curve_evidence.append({'experiment_id':r['experiment_id'],'path':r['curves_path'],
                'sha256':runner.sha(r['curves_path']),'teacher_first':ds[0],
                'teacher_best':min(ds,key=lambda q:q['teacher_selection_normalized_mse']),
                'teacher_last':ds[-1],'label_first':ls[0],
                'label_best':min(ls,key=lambda q:q['selection_objective']),
                'label_last':ls[-1],'selected_label_epoch':r['selected_epochs'],
                'selected_teacher_epoch':r['selected_distill_epochs'],
                'same_weight_steps':r['same_weights_step_ablation']})
    assert len(rows)==36 and maximum_error<1e-12
    comparison=[]
    for eid in sorted(teacher_ids):
        c=candidates[eid]
        assert c['complete_seed_count']==2
        prior='B005_direct_basis_'+eid.split('_')[-1]
        if '_only_' in eid:prior=None
        comparison.append({'experiment_id':eid,'mean_time_wmape':c['mean_fold_metrics']['test'],
            'matched_parent_time_wmape':c['mean_fold_metrics']['parent_test'],
            'paired_parent_gain':c['mean_fold_gain'],'seed_gains':[s['mean_fold_gain'] for s in c['seed_runs']],
            'B005_time_wmape':candidates[prior]['mean_fold_metrics']['test'] if prior else None,
            'source_hash':c['source_hash']})
    review={'reviewed_at':datetime.now(timezone.utc).isoformat(),'batch':'B006',
        'completed_teacher_jobs':12,'completed_teacher_fold_results':36,'metric_recompute_max_error':maximum_error,
        'teacher_results':comparison,'representative_curves':curve_evidence,
        'findings':[
            'Teacher initialization improves Attention vs B005 but every complete seed remains below matched cold T2.',
            'Teacher-only Attention is approximately as good as label refinement; increasing label epochs is unsupported.',
            'Non-Attention teacher approximation error remains much higher: restricted value/tanh token geometry may lose successful historical functions.',
            'Same-checkpoint PC updates can improve predictions but do not establish superiority to T2.',
            'Squared/Huber spline branch was independently reviewed and retired in REVIEW_B006_SPLINE.json.'],
        'decision':'Retire coarse-token teacher recipes; keep useful teacher initialization while changing representation and opening rate supervision.',
        'official_score_comparison':False,'confirmation_used':False,
        'data_limit':'Three reused historical development folds; no fresh external generalization claim.'}
    runner.save(ROOT/'REVIEW_B006.json',review)
    observed=sorted(candidates)
    prior={e['experiment_id']:e for e in runner.read(ROOT/'proposals/B006.json')['experiments']}
    definitions=[('pc0',False,0,0.),('pc3',False,3,0.),('att0',True,0,0.),('att3',True,3,0.),
                 ('pc3_rate',False,3,.25),('att3_rate',True,3,.25)]
    experiments=[]
    for order,(name,attention,steps,rate) in enumerate(definitions,40):
        origin='B006_teacher_basis_'+('att' if attention else 'pc')+str(steps)
        e=copy.deepcopy(prior[origin]);e['experiment_id']='B007_spline_'+name
        e['family']='group_attention_pc' if attention else 'predictive_coding'
        e['config'].update(family=e['family'],input_view='task_spline_blocks',
                           group_attention=attention,hidden=0,raw_skip=False,
                           auxiliary_rate_weight=rate)
        e['config'].pop('use_attention',None)
        e.update(observed_history_ids=observed,experiment_order=order,priority=1,
            mechanism_parent_experiment=origin,
            hypothesis='Teacher improves Attention but coarse inputs still fail to represent T2. Fit-only spline main/tensor blocks preserve its input geometry; optional training-only rate supervision tests cross-target latent structure.',
            structural_edit='13 spline-block encoders and optional group Attention with zero/three-step task-gradient PC; rate auxiliary head enabled only for matched three-step variants.')
        experiments.append(e)
    new_policy={'policy_id':'B007_spline_geometry_and_rate_structure','parent_policy_id':'B006_teacher_function_and_robust_origin',
        'authored_by':'Codex after actual B006 results, curves and independent prediction recomputation',
        'observed_history_ids':observed,'evidence':str(ROOT/'REVIEW_B006.json'),
        'evidence_sha256':runner.sha(ROOT/'REVIEW_B006.json'),
        'policy_mutation':'Replace coarse tokens by successful historical spline geometry; add a separate shared-rate supervision mechanism, not a width/depth or seed sweep.',
        'rrsi_edit_history':runner.read(ROOT/'POLICY_EDIT_B006.json')['rrsi_edit_history']+['B007 spline-block function geometry and training-only rate objective'],
        'edit_budget':'Two substantive changes, four same-geometry step controls plus two matched rate-aux variants; two seeds each, 36 outer fold fits.',
        'stall_action':'Do not repeat teacher coarse-token or standalone robust-spline recipes; preserve Attention with changed representational assumptions.',
        'critic':'Spline knots and normalization fit only current fit rows; rate labels only training rows; selection optimizes Time only; deployed Iron inherited; inference takes no true labels.',
        'pruner':'Retire nonpositive complete recipes rather than extend failed refinement epochs or seed grids.',
        'observed_replay':feedback['policy_replay'],
        'replay_limit':'Observed branch scheduling only; unknown B007 rewards null. Reused folds do not establish independent multi-world policy gains.',
        'multi_world_policy_selection':feedback['multi_world_policy_selection'],
        'unknown_new_rewards':{e['experiment_id']:None for e in experiments},
        'tests':'20 passed, 18 subtests passed: worker/models/structured basis/input view boundaries',
        'official_scores_used_for_selection':False}
    runner.save(ROOT/'POLICY_EDIT_B007.json',new_policy)
    proposal={'batch':'B007','authored_by':'Codex from measured B006 representation and optimization evidence',
        'evidence':str(ROOT/'REVIEW_B006.json'),'policy':str(ROOT/'POLICY_EDIT_B007.json'),
        'data_boundary':'Official train only; fit-only spline transforms; existing honest OOF teacher; rate from training Iron/Time only, never from query truth.',
        'experiments':experiments}
    path=ROOT/'proposals/B007.json'
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    queued=runner.queue(path)
    new_policy.update(proposal_path=str(path),proposal_sha256=runner.sha(path),
                      frozen_source_hash=queued['source_hash'])
    runner.save(ROOT/'POLICY_EDIT_B007.json',new_policy)
    state=runner.read(ROOT/'SUPERVISOR_STATE.json',{})
    state['reviewed_jobs']=sorted(set(state.get('reviewed_jobs',[]))|{r['job_id'] for r in rows})
    state.update(last_action='Reviewed all B006 teacher outcomes; tested and froze B007 spline geometry and rate-supervision batch.',
                 next_review='2026-09-30T17:30:00+08:00',last_review_at=datetime.now(timezone.utc).isoformat())
    runner.save(ROOT/'SUPERVISOR_STATE.json',state)
    print(queued)


if __name__=='__main__':main()
