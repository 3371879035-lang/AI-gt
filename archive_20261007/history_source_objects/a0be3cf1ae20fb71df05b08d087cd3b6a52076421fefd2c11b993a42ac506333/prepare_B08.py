"""Review genuine energy motion; prepare the missing matched W07 train teachers."""
from pathlib import Path
import numpy as np
import runner
ROOT = Path(__file__).resolve().parent
summary = runner.read(ROOT/'LOCAL_SUMMARY.json')
rows = [s for s in summary['summaries'] if s['experiment_id'].startswith(('S2_C044', 'S2_C045', 'S2_C046'))]
if len(rows) != 3 or not all(s['completed'] for s in rows): raise ValueError('B07 incomplete')
observations = []
for p in sorted((ROOT/'results').glob('*.json')):
    r = runner.read(p)
    if not r['experiment_id'].startswith(('S2_C044', 'S2_C045', 'S2_C046')): continue
    curves = runner.read(r['curves_path'])['selection']
    ablation = r['same_weights_step_ablation']
    observations.append({'experiment': r['experiment_id'], 'fold': r['split'], 'settings': r['selected_settings'],
        'curves': [curves[0], curves[len(curves)//2], curves[-1]], 'train': r['metrics']['train_full'],
        'outer': r['metrics']['test_full'],
        'step_summary': {k: {'score': v['metrics']['score'], 'mean_abs_movement': v['mean_abs_movement_vs_k0'],
                            'energy_first_last': [v['energy_trajectory'][0], v['energy_trajectory'][-1]] if v['energy_trajectory'] else []}
                         for k, v in ablation.items()}})
references = []
for fold in ('dev0', 'dev1', 'dev2'):
    done = runner.read(ROOT/'artifacts'/('W07b_baseline_'+fold)/'DONE.json')
    with np.load(done['prediction_path'], allow_pickle=False) as data:
        references.append({'fold': fold, 'available_array_names': list(data.files), 'has_selection_or_train_oof': 'train_oof' in data or 'selection_train_oof' in data})
    if references[-1]['has_selection_or_train_oof']: raise ValueError('Diagnosis is stale: nested W07 outputs already available')
runner.save(ROOT/'B07_FEEDBACK_REVIEW.json', {'time': runner.now().isoformat(), 'summaries': rows, 'observations': observations,
    'missing_W07_training_contract': references,
    'diagnosis': ['B07 has genuine joint latent/target movement and lower inference energy; it is not an inert implementation. Actual Time WMAPE nevertheless worsens, so do not call energy reduction a forecasting gain.',
                  'Median readout also fails to recover consistent improvement. Do not repeat NCE epochs, attention depth, inference-step or random-seed sweeps.',
                  'All current residual children are anchored to the exact T2 seven-network recipe; W07 is only an outer validation benchmark. Its imported reference contains no nested training/selection OOF teachers.',
                  'Changing the origin to W07 safely therefore requires a real nested reconstruction, not copying its query predictions or old full-data calibration into training. Build the missing lawful W07 teacher contract first.',
                  'This is baseline/teacher preparation, not a new candidate improvement. After completion select a genuinely changed cross-member/parent origin mechanism using same-recipe local comparison.'],
    'official_score_used': False, 'historical_development_reused': True})
observed = [s['experiment_id'] for s in summary['summaries']]
experiments = []
for i, fold in enumerate(('dev0', 'dev1', 'dev2')):
    eid = 'S2_P0'+str(47+i)+'_NestedW07_'+fold
    experiments.append({'experiment_id': eid, 'mechanism_id': eid, 'kind': 'nested_parent_build', 'family': 'w07_nested_parent',
        'parent_id': 'canonical_fixed_T2_seven_network_v1', 'mechanism_parent_experiment': 'S2_C044_AttentionJointDensityPC',
        'config': {'family': 'w07_nested_parent', 'target_parent': 'W07b_19_unique_members_fold_internal_calibration_v1', 'task_weights': [0, 1]},
        'folds': [fold], 'seeds': [261001], 'hypothesis': 'A matched W07 origin cannot be tested without row-excluding training and independent selection teachers; build that missing contract without loading deployed weights.',
        'structural_edit': 'Fully nested W07 training/selection OOF and within-each-fit calibration contract',
        'component_edits': ['parent_origin/W07_nested_contract', 'calibration/nested_fit_only'],
        'tags': ['independent', 'parent_preparation_not_performance'], 'priority': i, 'experiment_order': 47+i,
        'estimated_cost_seconds': 1800, 'observed_history_ids': observed, 'external_evidence_refs': ['B07_FEEDBACK_REVIEW.json', 'PARENT_ENGINE_IMPORT.json'],
        'claims_scope': 'Preparation only; no candidate score or independent-world performance claim; old directories read only during import, never used by new training workers'})
runner.save(ROOT/'proposals/B08_missing_nested_W07_origin.json', {'batch': 'S2_B08', 'created_at': runner.now().isoformat(), 'experiments': experiments})
state = runner.read(ROOT/'SUPERVISOR_STATE.json')
terminal = [p.stem for p in (ROOT/'status').glob('*.json') if runner.read(p)['status'] == 'completed']
state.update(reviewed_jobs=sorted(set(state['reviewed_jobs']+terminal)), latest_review='B07_FEEDBACK_REVIEW.json', status='B08_TESTED_READY_TO_QUEUE', research_state='BUILD_MISSING_MATCHED_W07_TEACHERS')
runner.save(ROOT/'SUPERVISOR_STATE.json', state)
print({'reviewed_jobs': len(state['reviewed_jobs']), 'new_preparation_jobs': [e['experiment_id'] for e in experiments]})
