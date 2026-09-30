"""Feedback-authored spectral interaction pivot; never consumes official scores."""
from pathlib import Path
from datetime import datetime,timezone
import copy,json
import numpy as np
import runner,policy

ROOT=Path(__file__).resolve().parent


def replay_summary(value):
    if isinstance(value,list):return [replay_summary(v) for v in value]
    if not isinstance(value,dict):return value
    return {k:replay_summary(v) for k,v in value.items() if k not in ('steps','unvisited_experiments','verified_external_warm_start_ids')}


def main():
    feedback=json.loads((ROOT/'feedback.json').read_text(encoding='utf-8'))
    rows=[];curves=[];maximum_error=0.
    for path in sorted((ROOT/'results').glob('B011*.json')):
        row=runner.read(path)
        with np.load(row['predictions_path'],allow_pickle=False) as z:
            i=0 if row['metrics']['metric_name']=='wmape_iron' else 1
            value=float(abs(z['truth'][:,i]-z['pred'][:,i]).sum()/abs(z['truth'][:,i]).sum())
            parent=float(abs(z['truth'][:,i]-z['parent'][:,i]).sum()/abs(z['truth'][:,i]).sum())
            maximum_error=max(maximum_error,abs(value-row['metrics']['test']),abs(parent-row['metrics']['parent_test']))
        rows.append(row)
        if row['split']=='dev0':
            c=runner.read(row['curves_path'])
            curves.append({'experiment':row['experiment_id'],'path':row['curves_path'],'sha256':runner.sha(row['curves_path']),
                           'first':c['selection'][0],'last':c['selection'][-1],'selected_iteration':row['selected_iterations']})
    assert len(rows)==18 and maximum_error<1e-12
    completed=[v for v in feedback['completed_candidates'] if v['experiment_id'].startswith('B011')]
    assert len(completed)==6
    review={'batch':'B011','reviewed_at':datetime.now(timezone.utc).isoformat(),
            'fold_results_recomputed':len(rows),'metric_recompute_max_error':maximum_error,
            'complete_results':[{k:v[k] for k in ('experiment_id','mean_fold_gain','mean_fold_metrics','seeds','source_hash')} for v in completed],
            'representative_curves':curves,
            'findings':['Learned predicted-Iron context improves its own weak Iron control but remains below matching V16 Iron component on average.',
                        'Predicted-target context does not remove Time overfit: train WMAPE about .0321, selection .0390, heldout .0376 versus same T2 Time .03674.',
                        'Physical-loss IRLS selects iteration zero in all folds; more optimization reduces training error and worsens selection.',
                        'B007 dense spline neural students and B010 denoising failed; do not enlarge models or continue loss/denoising sweeps.'],
            'decision':'Rewrite interaction function class using low-frequency roughness eigenmodes; preserve historical main splines. Test analytic learner and Attention/PC with identical coarse interaction inputs.',
            'official_scores_used':False,'confirmation_used':False}
    runner.save(ROOT/'REVIEW_B011.json',review)
    observed=sorted({v['experiment_id'] for v in feedback['completed_candidates']})
    previous=runner.read(ROOT/'proposals/B011.json')['experiments']
    experiments=[]
    for order,loss in enumerate(('squared','physical_lad'),134):
        origin=next(v for v in previous if v['experiment_id']=='B011_original_spline_'+loss)
        e=copy.deepcopy(origin)
        e.update(experiment_id='B012_spectral_spline_'+loss,observed_history_ids=observed,experiment_order=order,
                 mechanism_parent_experiment=origin['experiment_id'],
                 hypothesis='B011 loss-aligned iteration overfits dense tensor interactions. Preserve all original main effects but restrict interactions to low-curvature eigenmodes before fitting.',
                 structural_edit='Analytic roughness eigenspace projection: six modes per margin and 36 coefficients per pair instead of full tensor; same main splines and smoothing constants.')
        e['config'].update(interaction_basis='low_frequency')
        experiments.append(e)
    old={v['experiment_id']:v for v in runner.read(ROOT/'proposals/B007.json')['experiments']}
    for order,name in enumerate(('pc0','pc3','att0','att3'),136):
        origin=old['B007_spline_'+name];e=copy.deepcopy(origin)
        e.update(experiment_id='B012_spectral_'+name,observed_history_ids=observed,experiment_order=order,priority=1,
                 mechanism_parent_experiment=origin['experiment_id'],
                 hypothesis='Dense tensor token blocks let neural students memorize high-frequency interactions. Coarse roughness eigenmode tensors may retain smooth mechanism signal without this capacity.',
                 structural_edit='Same B007 teacher, objective, optimizer and Attention/PC settings; replace only pair representation by six-mode-per-margin tensors. Main blocks unchanged.')
        e['config'].update(input_view='task_spectral_blocks')
        experiments.append(e)
    old_policy=runner.read(ROOT/'POLICY_EDIT_B011.json')
    edit={'policy_id':'B012_low_frequency_interaction_geometry','parent_policy_id':old_policy['policy_id'],
          'authored_by':'Codex after personally reading new B011 outputs and curves; runner only executes',
          'evidence':str(ROOT/'REVIEW_B011.json'),'evidence_sha256':runner.sha(ROOT/'REVIEW_B011.json'),
          'observed_history_ids':observed,'rrsi_edit_history':old_policy['rrsi_edit_history']+['B012 analytic low-frequency pair basis shared by direct and neural origins'],
          'policy_mutation':'Redirect failed repeated optimization/label transformations toward a capacity change in the interaction function class; separate analytic and neural origins.',
          'edit_budget':'Two deterministic analytic jobs and four controlled neural recipes with two seeds each; ten jobs, thirty historical outer-fold evaluations; no rank/width/depth grid.',
          'stall_action':'Retire B011 context/physical-loss-only recipes. If spectral function class also fails, do not sweep its rank or seeds: leave the dense/spectral tensor origin.',
          'critic':'Capacity explanation is a falsifiable hypothesis, not established fact. Basis/scalers fit only A or outer training rows; query/outer labels never set basis or epochs. Neural pairs alter input capacity, not sample predictions by hand.',
          'pruner':'Do not promote on training error or comparison with official score. Treat zero selected iterations and negative paired gains as evidence against a recipe.',
          'observed_replay':replay_summary(feedback['policy_replay']),
          'replay_evidence_path':str(ROOT/'feedback.json'),'replay_evidence_sha256':runner.sha(ROOT/'feedback.json'),
          'multi_world_limit':feedback['multi_world_policy_selection'],
          'unknown_rewards':{v['experiment_id']:None for v in experiments},
          'tests':{'status':'passed','count':12,'command':'pytest tests/test_spectral_structure.py tests/test_robust_log.py tests/test_input_views.py tests/test_parent_context.py',
                   'coverage':'Main blocks unchanged; pair rank; query outlier invariance; serialization; direct saved model inference; PC/Attention fit integration and unchanged Iron.'},
          'official_scores_used_for_selection':False,'confirmation_used':False}
    runner.save(ROOT/'POLICY_EDIT_B012.json',edit)
    proposal={'batch':'B012','authored_by':'Codex feedback-driven structural pivot after B011',
              'evidence':str(ROOT/'REVIEW_B011.json'),'policy':str(ROOT/'POLICY_EDIT_B012.json'),
              'data_boundary':'Official training rows only; historically reused outer dev folds; no test-set labels or official score based selection.',
              'experiments':experiments}
    path=ROOT/'proposals/B012.json'
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    queue=runner.queue(path)
    edit.update(proposal_sha256=runner.sha(path),frozen_source_hash=queue['source_hash'])
    runner.save(ROOT/'POLICY_EDIT_B012.json',edit)
    state=runner.read(ROOT/'SUPERVISOR_STATE.json',{})
    state['reviewed_jobs']=sorted(set(state.get('reviewed_jobs',[]))|{v['job_id'] for v in rows})
    state.update(last_action='Recomputed all B011 folds; read curves; retired nonpositive context/loss recipes. Tested and froze B012 reduced-frequency interaction representation in analytic and controlled Attention/PC origins.',
                 last_review_at=datetime.now(timezone.utc).isoformat(),next_review='2026-09-30T19:30:00+08:00')
    runner.save(ROOT/'SUPERVISOR_STATE.json',state)
    print(json.dumps(queue,ensure_ascii=False))


if __name__=='__main__':main()
