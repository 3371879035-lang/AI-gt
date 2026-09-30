"""Feedback-driven change from tensor/teacher imitation to learned residual geometry."""
from pathlib import Path
from datetime import datetime,timezone
import copy,json
import numpy as np
import runner

ROOT=Path(__file__).resolve().parent


def main():
    feedback=runner.read(ROOT/'feedback.json');rows=[];curves=[];maximum_error=0.
    for path in sorted((ROOT/'results').glob('B012*.json')):
        row=runner.read(path)
        with np.load(row['predictions_path'],allow_pickle=False) as z:
            value=float(abs(z['truth'][:,1]-z['pred'][:,1]).sum()/abs(z['truth'][:,1]).sum())
            parent=float(abs(z['truth'][:,1]-z['parent'][:,1]).sum()/abs(z['truth'][:,1]).sum())
            maximum_error=max(maximum_error,abs(value-row['metrics']['test']),abs(parent-row['metrics']['parent_test']))
        rows.append(row)
        if row['split']=='dev0':
            c=runner.read(row['curves_path'])
            curves.append({'experiment':row['experiment_id'],'seed':row['seed'],'path':row['curves_path'],
                           'sha256':runner.sha(row['curves_path']),'first':c['selection'][0],'last':c['selection'][-1],
                           'selected_epoch':row['selected_epochs'],'same_checkpoint_step_ablation':row.get('same_weights_step_ablation'),
                           'distill_first':c.get('distill_selection',[None])[0],
                           'distill_last':c.get('distill_selection',[None])[-1]})
    assert len(rows)==30 and maximum_error<1e-12
    complete=[v for v in feedback['completed_candidates'] if v['experiment_id'].startswith('B012')]
    assert len(complete)==6
    review={'batch':'B012','reviewed_at':datetime.now(timezone.utc).isoformat(),
            'fold_results_recomputed':30,'metric_recompute_max_error':maximum_error,
            'complete_results':[{k:v[k] for k in ('experiment_id','mean_fold_gain','min_seed_gain','max_seed_gain','mean_fold_metrics','source_hash')} for v in complete],
            'representative_curves':curves,
            'findings':['Spectral squared spline improves its own B011 full-tensor control but remains below matching T2 Time: .037425 versus .036736 WMAPE.',
                        'MAE-aligned spectral solver is worse than its squared control; do not pursue more IRLS iterations or rank sweeps.',
                        'All completed spectral neural recipes remain negative for both seeds. Many chosen supervised epochs are zero after imperfect teacher imitation.',
                        'Same-checkpoint Attention PC steps can improve their own zero-step output, but do not surpass parent; iterative inference effect is not a candidate promotion.',
                        'Historical replay has zero positive-discovery area for this Time-direct context. Changing scheduling alone cannot make these known outcomes positive.'],
            'decision':'Leave full-target spline/teacher imitation. Learn low-dimensional rotated coordinates from independently OOF training residual moments, with unsupervised PCA controls, then fit median residuals or task-supervised neural corrections.',
            'official_scores_used':False,'confirmation_used':False}
    runner.save(ROOT/'REVIEW_B012.json',review)
    observed=sorted({v['experiment_id'] for v in feedback['completed_candidates']})
    base=runner.read(ROOT/'proposals/B012.json')['experiments'][0]
    experiments=[]
    for order,(index,kind) in enumerate([(1,'pca'),(1,'sliced_moments'),(0,'pca'),(0,'sliced_moments')],140):
        e=copy.deepcopy(base)
        e.update(experiment_id='B013_projected_'+('iron' if index==0 else 'time')+'_'+kind,
                 family='projection_residual',entrypoint='alternative_worker.py',seeds=[26093001],
                 config={'family':'projection_residual','target_index':index,'projection_kind':kind},
                 experiment_order=order,observed_history_ids=observed,priority=1,
                 mechanism_parent_experiment='B012_spectral_spline_squared' if index else 'B011_conditional_iron_on',
                 hypothesis='Fixed axis-aligned field interactions may miss a smooth oblique residual signal. Learn four training-only projection directions from sliced first/second residual moments, then a sparse median spline correction; PCA controls labels in the projection stage.',
                 structural_edit='Whitened residual-conditioned moment operator replaces prespecified tensor axes; four directions, five-knot univariate splines, fixed L1 median fit, honest parent output preserved if internal selection rejects correction.')
        experiments.append(e)
    prior={v['experiment_id']:v for v in runner.read(ROOT/'proposals/B008.json')['experiments']}
    definitions=[('pca_pc3','pca','pc3'),('moments_pc0','sliced_moments','pc0'),('moments_pc3','sliced_moments','pc3'),
                 ('moments_att0','sliced_moments','att0'),('moments_att3','sliced_moments','att3')]
    for order,(name,kind,origin) in enumerate(definitions,144):
        e=copy.deepcopy(prior['B008_parent_'+origin])
        e.update(experiment_id='B013_'+name,observed_history_ids=observed,experiment_order=order,priority=1,
                 mechanism_parent_experiment='B008_parent_'+origin,
                 hypothesis='Teacher imitation and dense spline networks repeatedly stall. A fresh exact-parent residual model may learn smooth corrections more efficiently in a training-residual-supervised rotated subspace; PCA and zero-step controls test signal and iterative inference separately.',
                 structural_edit='Replace raw/parent-context field tokens by four fitted residual-moment direction tokens. No teacher pretraining. Preserve original parent via zero-initialized log-ratio output; identical training recipe within PCA/moment and PC-step controls.')
        e['config'].update(input_view='residual_projection',projection_kind=kind,teacher_pretrain=False,context_only=False)
        experiments.append(e)
    replay={context:{name:{k:p.get(k) for k in ('policy','consumed_work_seconds','best_observed_signed_gain','positive_discovery_area','first_positive_discovery_work_seconds','limits')}
                     for name,p in values.items()} for context,values in feedback['policy_replay'].items()}
    old=runner.read(ROOT/'POLICY_EDIT_B012.json')
    edit={'policy_id':'B013_learned_residual_direction_origin','parent_policy_id':old['policy_id'],
          'authored_by':'Codex from completed B012 arrays, representative curves and observed history replay',
          'evidence':str(ROOT/'REVIEW_B012.json'),'evidence_sha256':runner.sha(ROOT/'REVIEW_B012.json'),
          'observed_history_ids':observed,'rrsi_edit_history':old['rrsi_edit_history']+['B013 training-residual-conditioned oblique geometry; leave fixed tensor and complete teacher-imitation origin'],
          'policy_mutation':'Known completed Time-direct context remains entirely negative. Redirect to learning coordinates from honest residual structure, retaining an exact parent baseline and control for supervised projection.',
          'edit_budget':'Four deterministic target/projection controls plus five neural controlled recipes with two seeds: fourteen jobs, forty-two historical outer-fold evaluations; no dimension or penalty grid.',
          'stall_action':'Retire dense and spectral tensor/teacher-imitation recipes. If residual projections fail, do not rotate ranks or training seeds as a new direction.',
          'critic':'Supervised directions can themselves overfit. Fit directions, whitening and spline only on A during internal selection, refit only on outer train with fixed settings; query inputs do not update them. Inputs are official features, training targets and independent OOF predictions only.',
          'pruner':'Compare own PCA and iterative controls and matching local parent; positive training fit or iterative energy reduction alone cannot promote a candidate.',
          'observed_replay':replay,'replay_evidence_sha256':runner.sha(ROOT/'feedback.json'),
          'multi_world_limit':feedback['multi_world_policy_selection'],
          'unknown_rewards':{e['experiment_id']:None for e in experiments},
          'tests':{'status':'passed','count':18,'coverage':'Query independence; PCA label independence; frozen projection/model serialization; zero-signal rejection preserves parent exactly; Attention/PC worker integration; existing structural/spectral regression checks.'},
          'official_scores_used_for_selection':False,'confirmation_used':False}
    runner.save(ROOT/'POLICY_EDIT_B013.json',edit)
    proposal={'batch':'B013','authored_by':'Codex feedback-driven origin change',
              'evidence':str(ROOT/'REVIEW_B012.json'),'policy':str(ROOT/'POLICY_EDIT_B013.json'),
              'data_boundary':'Official train rows only, honest parent OOF; reused historical outer dev and no official score selection.',
              'experiments':experiments}
    path=ROOT/'proposals/B013.json'
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    queue=runner.queue(path);edit.update(proposal_sha256=runner.sha(path),frozen_source_hash=queue['source_hash'])
    runner.save(ROOT/'POLICY_EDIT_B013.json',edit)
    state=runner.read(ROOT/'SUPERVISOR_STATE.json',{})
    state['reviewed_jobs']=sorted(set(state.get('reviewed_jobs',[]))|{v['job_id'] for v in rows})
    state.update(last_action='Independently audited all B012 folds and curves. Retired spectral/teacher-imitation failures; tested/froze learned residual projection origin with PCA and Attention/PC controls.',
                 last_review_at=datetime.now(timezone.utc).isoformat(),next_review='2026-09-30T20:00:00+08:00')
    runner.save(ROOT/'SUPERVISOR_STATE.json',state)
    print(json.dumps(queue,ensure_ascii=False))


if __name__=='__main__':main()
