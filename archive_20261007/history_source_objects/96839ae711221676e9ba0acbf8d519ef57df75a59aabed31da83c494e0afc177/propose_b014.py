"""Completed projection failure -> supervised conditional error distributions."""
from pathlib import Path
from datetime import datetime,timezone
import copy,json
import numpy as np
import runner

ROOT=Path(__file__).resolve().parent


def main():
    feedback=runner.read(ROOT/'feedback.json');rows=[];curves=[];error=0.
    for path in sorted((ROOT/'results').glob('B013*.json')):
        row=runner.read(path);index=0 if row['metrics']['metric_name']=='wmape_iron' else 1
        with np.load(row['predictions_path'],allow_pickle=False) as z:
            candidate=float(abs(z['truth'][:,index]-z['pred'][:,index]).sum()/abs(z['truth'][:,index]).sum())
            parent=float(abs(z['truth'][:,index]-z['parent'][:,index]).sum()/abs(z['truth'][:,index]).sum())
            error=max(error,abs(candidate-row['metrics']['test']),abs(parent-row['metrics']['parent_test']))
        rows.append(row)
        if row['split']=='dev0':
            curve=runner.read(row['curves_path'])
            curves.append({'experiment':row['experiment_id'],'seed':row['seed'],'path':row['curves_path'],
                'sha256':runner.sha(row['curves_path']),'first':curve['selection'][0],'last':curve['selection'][-1],
                'selected':row.get('selected_settings',row['selected_epochs']),
                'same_checkpoint_steps':row.get('same_weights_step_ablation')})
    assert len(rows)==42 and error<1e-12
    candidates=[v for v in feedback['completed_candidates'] if v['experiment_id'].startswith('B013')]
    assert len(candidates)==9
    review={'batch':'B013','reviewed_at':datetime.now(timezone.utc).isoformat(),
        'fold_predictions_recomputed':42,'metric_recompute_max_error':error,
        'results':[{k:c[k] for k in ('experiment_id','mean_fold_gain','min_seed_gain','max_seed_gain','mean_fold_metrics','source_hash')} for c in candidates],
        'representative_curves':curves,
        'findings':['None of the nine projected recipes improves the matching local parent in aggregate.',
                    'PCA PC3 has one tiny positive seed and one negative seed; its mean is negative. Do not promote by choosing the lucky seed.',
                    'Supervised residual directions do not beat the PCA control; no evidence to expand projection rank or slice count.',
                    'Most neural dev0 selection paths choose exact-parent epoch zero while training absolute error decreases. Learned residual geometry alone does not fix this failure.',
                    'Iron supervised projection is rejected on every fold and equals its parent. This is a measured zero, not an unknown or a gain.'],
        'decision':'Retire residual-projection magnitude regression. Change supervision to fit a conditional ordered error distribution and decode its median, with proper CDF score/categorical controls and neural/tree origins.',
        'official_score_selection':False,'confirmation_used':False}
    runner.save(ROOT/'REVIEW_B013.json',review)
    observed=sorted({v['experiment_id'] for v in feedback['completed_candidates']})
    base=runner.read(ROOT/'proposals/B013.json')['experiments'][0]
    groups=runner.read(ROOT/'proposals/B008.json')['experiments'][0]['config']['feature_groups']
    definitions=[('time_tree',1,'histogram',0,'categorical'),('iron_tree',0,'histogram',0,'categorical'),
        ('time_mlp_rps',1,'mlp',0,'cdf_rps'),('time_pc0_rps',1,'predictive_coding',0,'cdf_rps'),
        ('time_pc3_rps',1,'predictive_coding',3,'cdf_rps'),('time_att0_rps',1,'group_attention_pc',0,'cdf_rps'),
        ('time_att3_rps',1,'group_attention_pc',3,'cdf_rps'),('time_att3_categorical',1,'group_attention_pc',3,'categorical'),
        ('iron_pc3_rps',0,'predictive_coding',3,'cdf_rps')]
    experiments=[]
    for order,(name,index,body,steps,objective) in enumerate(definitions,150):
        e=copy.deepcopy(base)
        e.update(experiment_id='B014_ordinal_'+name,family='ordinal_residual',entrypoint='alternative_worker.py',
            experiment_order=order,observed_history_ids=observed,seeds=[26093001] if body=='histogram' else [26093001,26093002],
            mechanism_parent_experiment='B013_moments_att3' if 'att' in name else 'B013_moments_pc3',
            hypothesis='Repeated weak residual point estimates overfit or fall back to the parent. Learning ordered conditional error probabilities can expose asymmetry or tail structure missed by magnitude regression; the median remains the absolute-error decision. This signal may still be absent.',
            structural_edit='Replace point regression by a fit-only ordinal error grid and monotone categorical CDF. Compare proper ordered CDF score with categorical loss, PC0/PC3 with Attention0/Attention3, and MLP/histogram origins. No teacher imitation or supervised projections.',
            config={'family':'ordinal_residual','target_index':index,'body_family':body,'ordinal_objective':objective,
                    'feature_groups':copy.deepcopy(groups),'dim':8,'pc_steps':steps,'hidden':0,'raw_skip':False,
                    'max_epochs':180,'lr':.002,'batch_size':128})
        experiments.append(e)
    old=runner.read(ROOT/'POLICY_EDIT_B013.json')
    replay={context:{name:{k:p.get(k) for k in ('policy','consumed_work_seconds','best_observed_signed_gain','positive_discovery_area','first_positive_discovery_work_seconds','limits')}
                    for name,p in values.items()} for context,values in feedback['policy_replay'].items()}
    edit={'policy_id':'B014_conditional_error_distribution_supervision','parent_policy_id':old['policy_id'],
        'authored_by':'Codex after reading all B013 arrays, representative training/selection curves and observed history replay',
        'evidence':str(ROOT/'REVIEW_B013.json'),'evidence_sha256':runner.sha(ROOT/'REVIEW_B013.json'),
        'observed_history_ids':observed,'rrsi_edit_history':old['rrsi_edit_history']+['B014 ordered conditional error distribution instead of weak point residuals'],
        'policy_mutation':'Change target representation and proper supervision, not projection rank, training seeds or larger capacity. Keep independent categorical/tree and no-PC controls.',
        'edit_budget':'Nine declared recipes: two deterministic histogram controls and seven neural recipes with two seeds; sixteen jobs, forty-eight historical outer-fold evaluations. No threshold, dimension or loss-weight grid.',
        'stall_action':'Completed B013 is negative or unchanged. Stop residual projection recipes. If ordinal supervision fails, do not keep tuning its bin boundaries or adding random seeds as a new direction.',
        'critic':'Probability score improvement need not lower physical WMAPE. Inspect both distribution loss and matching parent error; if most checkpoints fall back, do not claim learned distribution helps. Reused historical dev is not independent confirmation.',
        'noise_floor':'A single positive seed or sub-millipoint difference does not establish transferable progress; retain all signed paired fold/seed differences without a fabricated official comparison.',
        'pruner':'Only internally selected epochs/enable decisions; fixed outer refit uses no outer labels. Train-only quantile bins/scaler, no query refitting, saved models must reproduce output.',
        'observed_replay':replay,'replay_evidence_sha256':runner.sha(ROOT/'feedback.json'),
        'multi_world_limit':feedback['multi_world_policy_selection'],
        'unknown_rewards':{e['experiment_id']:None for e in experiments},
        'tests':{'status':'passed','count':22,'coverage':'Ordered probability/median validity; actual Attention enabled; query independence; serialized neural/tree models; exact-parent zero-epoch fallback; no refit selection labels; existing parent-worker and structural regression checks.'},
        'official_scores_used_for_selection':False,'confirmation_used':False}
    runner.save(ROOT/'POLICY_EDIT_B014.json',edit)
    proposal={'batch':'B014','authored_by':'Codex evidence-driven change of supervision',
        'evidence':str(ROOT/'REVIEW_B013.json'),'policy':str(ROOT/'POLICY_EDIT_B014.json'),
        'data_boundary':'Official train only; independently OOF fit parents; repeated historical dev, no official score or confirmation selection.',
        'experiments':experiments}
    path=ROOT/'proposals/B014.json'
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    queued=runner.queue(path)
    edit.update(proposal_sha256=runner.sha(path),frozen_source_hash=queued['source_hash'])
    runner.save(ROOT/'POLICY_EDIT_B014.json',edit)
    state=runner.read(ROOT/'SUPERVISOR_STATE.json',{})
    state['reviewed_jobs']=sorted(set(state.get('reviewed_jobs',[]))|{r['job_id'] for r in rows})
    state.update(last_action='B012/B013 completed without reliable matching parent gains; replaced residual magnitude/projection fitting by ordered conditional distribution supervision, tested and froze B014 controls.',
        last_review_at=datetime.now(timezone.utc).isoformat(),next_review='2026-09-30T20:00:00+08:00')
    runner.save(ROOT/'SUPERVISOR_STATE.json',state)
    print(json.dumps(queued,ensure_ascii=False))


if __name__=='__main__':main()
