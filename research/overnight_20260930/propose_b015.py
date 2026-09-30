"""Review ordinal control evidence and change target inference mechanism."""
from pathlib import Path
from datetime import datetime,timezone
import copy,json
import numpy as np
import runner

ROOT=Path(__file__).resolve().parent


def main():
    feedback=runner.read(ROOT/'feedback.json');rows=[];curves=[];error=0.
    for path in sorted((ROOT/'results').glob('B014*.json')):
        row=runner.read(path);index=0 if row['metrics']['metric_name']=='wmape_iron' else 1
        with np.load(row['predictions_path'],allow_pickle=False) as z:
            predicted=float(abs(z['truth'][:,index]-z['pred'][:,index]).sum()/abs(z['truth'][:,index]).sum())
            parent=float(abs(z['truth'][:,index]-z['parent'][:,index]).sum()/abs(z['truth'][:,index]).sum())
            error=max(error,abs(predicted-row['metrics']['test']),abs(parent-row['metrics']['parent_test']))
        rows.append(row)
        if row['split']=='dev0' or (row['experiment_id']=='B014_ordinal_time_att3_rps' and row['split']=='dev2'):
            c=runner.read(row['curves_path'])
            curves.append({'experiment':row['experiment_id'],'seed':row['seed'],'fold':row['split'],
                'path':row['curves_path'],'sha256':runner.sha(row['curves_path']),
                'first':c['selection'][0],'last':c['selection'][-1],
                'selected':row['selected_settings'],'same_checkpoint_steps':row['same_weights_step_ablation']})
    assert len(rows)==48 and error<1e-12
    candidates=[c for c in feedback['completed_candidates'] if c['experiment_id'].startswith('B014')]
    assert len(candidates)==9
    ordinal=next(c for c in candidates if c['experiment_id']=='B014_ordinal_time_att3_rps')
    ensemble=[]
    for fold in ('dev0','dev1','dev2'):
        matches=[r for r in rows if r['experiment_id']=='B014_ordinal_time_att3_rps' and r['split']==fold]
        assert len(matches)==2
        arrays=[dict(np.load(r['predictions_path'],allow_pickle=False)) for r in matches]
        assert np.array_equal(arrays[0]['truth'],arrays[1]['truth']) and np.array_equal(arrays[0]['parent'],arrays[1]['parent'])
        y=arrays[0]['truth'];parent=arrays[0]['parent'];pred=(arrays[0]['pred']+arrays[1]['pred'])/2
        baseline=float(abs(y[:,1]-parent[:,1]).sum()/abs(y[:,1]).sum())
        value=float(abs(y[:,1]-pred[:,1]).sum()/abs(y[:,1]).sum())
        ensemble.append({'fold':fold,'equal_seed_average_wmape':value,'parent_wmape':baseline,'paired_gain':baseline-value})
    review={'batch':'B014','reviewed_at':datetime.now(timezone.utc).isoformat(),
        'fold_predictions_recomputed':48,'metric_recompute_max_error':error,
        'results':[{k:c[k] for k in ('experiment_id','mean_fold_gain','min_seed_gain','max_seed_gain','mean_fold_metrics','source_hash')} for c in candidates],
        'representative_curves':curves,'ordinal_attention_equal_seed_average':ensemble,
        'findings':['Ordered CDF Attention3 is the only positive mean recipe: Time gain 5.175552758712269e-6 fraction, not an official score.',
                    'The gain is solely seed 26093001/dev2; all other five seed-fold cases use the exact parent. Do not cherry-pick a seed or claim a stable improvement.',
                    'On that enabled checkpoint, three PC steps improve its own zero-PC output, so preserve this mechanism observation rather than declaring all Attention invalid.',
                    'Categorical Attention, PC controls and ordinal trees are negative or rejected. Training noise/bin fit improves while selection error commonly worsens.',
                    'Input-only latent reconstruction and point/CDF heads may leave the task variable itself outside inference. This is a testable mechanism hypothesis, not a proven bottleneck.'],
        'decision':'Preserve the tiny ordinal Attention signal in the watchlist without bin/rank/seed tuning. Change the next modeling origin to conditional denoising of a latent target-error state, with one-update and context-only controls.',
        'official_scores_used':False,'confirmation_used':False}
    runner.save(ROOT/'REVIEW_B014.json',review)
    watch=runner.read(ROOT/'FINALIST_WATCHLIST.json',{'candidates':[]})
    watch['candidates']=[c for c in watch['candidates'] if c.get('experiment_id')!=ordinal['experiment_id']]
    watch['candidates'].append({'experiment_id':ordinal['experiment_id'],'source_hash':ordinal['source_hash'],
        'parent_recipe_hash':ordinal['context'][1],'protocol_hash':ordinal['context'][2],
        'mean_fold_gain':ordinal['mean_fold_gain'],'seed_gain_min':ordinal['min_seed_gain'],'seed_gain_max':ordinal['max_seed_gain'],
        'status':'tiny_uneven_local_signal_not_promoted','evidence':str(ROOT/'REVIEW_B014.json'),
        'boundary':'Historical dev only. No official comparison. Finalist freeze/confirmation requires later explicit evidence review, not best seed selection.'})
    runner.save(ROOT/'FINALIST_WATCHLIST.json',watch)
    observed=sorted({c['experiment_id'] for c in feedback['completed_candidates']})
    prior=runner.read(ROOT/'proposals/B014.json')['experiments'];base=prior[0];groups=base['config']['feature_groups']
    definitions=[('time_mlp_one',1,'mlp',0,1,False),('time_mlp_iterative',1,'mlp',0,4,False),
        ('time_context_iterative',1,'mlp',0,4,True),('time_pc0_iterative',1,'predictive_coding',0,4,False),
        ('time_pc3_iterative',1,'predictive_coding',3,4,False),('time_att0_iterative',1,'group_attention_pc',0,4,False),
        ('time_att3_iterative',1,'group_attention_pc',3,4,False),('iron_pc3_iterative',0,'predictive_coding',3,4,False)]
    experiments=[]
    for order,(name,index,body,pc_steps,target_steps,context_only) in enumerate(definitions,160):
        e=copy.deepcopy(base)
        e.update(experiment_id='B015_denoising_'+name,family='conditional_denoising',entrypoint='alternative_worker.py',
            experiment_order=order,observed_history_ids=observed,seeds=[26093001,26093002],
            mechanism_parent_experiment='B014_ordinal_time_att3_rps' if 'att' in name else 'B014_ordinal_time_pc3_rps',
            hypothesis='Weak point and ordinal heads mostly revert to the parent. Predict known perturbations of training-only target errors, then infer the missing task error itself using conditional denoising. This may learn a useful conditional error field or merely a marginal shrinkage shortcut; context-only and one-update controls distinguish them.',
            structural_edit='Task error and perturbation scale are now latent inference inputs, rather than unavailable query labels. Fit-only Gaussian noise supervision; zero-initialized correction, fixed damped target-state updates and PC/Attention bodies. No larger-capacity or seed-only retry.',
            config={'family':'conditional_denoising','target_index':index,'body_family':body,
                'feature_groups':copy.deepcopy(groups),'dim':8,'pc_steps':pc_steps,'target_steps':target_steps,
                'context_only':context_only,'max_epochs':180,'batch_size':128})
        experiments.append(e)
    old=runner.read(ROOT/'POLICY_EDIT_B014.json')
    replay={context:{name:{k:p.get(k) for k in ('policy','consumed_work_seconds','best_observed_signed_gain','positive_discovery_area','first_positive_discovery_work_seconds','limits')}
                    for name,p in values.items()} for context,values in feedback['policy_replay'].items()}
    edit={'policy_id':'B015_conditional_target_error_inference','parent_policy_id':old['policy_id'],
        'authored_by':'Codex from actual B014 arrays, curves, same-checkpoint effects and observed replay',
        'evidence':str(ROOT/'REVIEW_B014.json'),'evidence_sha256':runner.sha(ROOT/'REVIEW_B014.json'),
        'observed_history_ids':observed,'rrsi_edit_history':old['rrsi_edit_history']+['B015 infer target error state through conditional denoising, not only observed-feature reconstruction'],
        'policy_mutation':'Keep ordinal Attention result as a small uneven signal; change latent task inference and supervision for the next budget, while retaining PC and Attention controlled bodies.',
        'edit_budget':'Eight recipes with two seeds: sixteen jobs, forty-eight historical outer-fold fits; fixed noise schedule and damping, no sigma/depth/rank search.',
        'stall_action':'Failed ordinal categorical/tree/PC recipes receive no parameter or seed retries. If this new conditional error field fails, move away from this denoising objective rather than increasing iterations blindly.',
        'critic':'Noise prediction may learn a shortcut ignoring observed fields. Context-only control, physical Time/Iron error and same-weights zero/one/four target inference reveal this. Deterministic relaxation need not equal a conditional median or unbiased sample.',
        'noise_floor':'The only B014 mean gain is approximately 0.000259 composite local points and confined to one of six cases; preserve but do not label reliable or infer an official improvement.',
        'pruner':'Epoch selected on internal labels only, fixed outer refit. Outer truth only in reported metrics. All scaling/noise normalization fit-only; deployment contains no true task labels.',
        'observed_replay':replay,'replay_evidence_sha256':runner.sha(ROOT/'feedback.json'),
        'multi_world_limit':feedback['multi_world_policy_selection'],
        'unknown_rewards':{e['experiment_id']:None for e in experiments},
        'tests':{'status':'passed','count':16,'coverage':'Query independence, actual Attention versus PC, frozen denoiser inference, zero-state/zero-epoch parent equality, context-only masking, no outer-label refit selection; existing ordinal and worker regression checks.'},
        'official_scores_used_for_selection':False,'confirmation_used':False}
    runner.save(ROOT/'POLICY_EDIT_B015.json',edit)
    proposal={'batch':'B015','authored_by':'Codex feedback-driven task inference origin change',
        'evidence':str(ROOT/'REVIEW_B014.json'),'policy':str(ROOT/'POLICY_EDIT_B015.json'),
        'data_boundary':'Official fit labels and independent OOF parent only; query target state is inferred, not provided. Reused historical dev only.',
        'experiments':experiments}
    path=ROOT/'proposals/B015.json'
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    queued=runner.queue(path);edit.update(proposal_sha256=runner.sha(path),frozen_source_hash=queued['source_hash'])
    runner.save(ROOT/'POLICY_EDIT_B015.json',edit)
    state=runner.read(ROOT/'SUPERVISOR_STATE.json',{})
    state['reviewed_jobs']=sorted(set(state.get('reviewed_jobs',[]))|{r['job_id'] for r in rows})
    state.update(last_action='Audited all B014 predictions and tiny single-fold ordinal Attention gain; archived watchlist, then changed to conditional target-error denoising with inference controls, tested and froze B015.',
        last_review_at=datetime.now(timezone.utc).isoformat(),next_review='2026-09-30T20:30:00+08:00')
    runner.save(ROOT/'SUPERVISOR_STATE.json',state)
    print(json.dumps(queued,ensure_ascii=False))


if __name__=='__main__':main()
