"""Review B05 actual curves; change modeling origin to smooth direct functions."""
from pathlib import Path
import runner
ROOT = Path(__file__).resolve().parent
summary = runner.read(ROOT/'LOCAL_SUMMARY.json')
rows = [s for s in summary['summaries'] if s['experiment_id'].startswith(('S2_C037', 'S2_C038', 'S2_C039', 'S2_C040'))]
if len(rows) != 4 or not all(s['completed'] for s in rows): raise ValueError('B05 not observed')
observations = []
for p in sorted((ROOT/'results').glob('*.json')):
    r = runner.read(p)
    if not r['experiment_id'].startswith(('S2_C037', 'S2_C038', 'S2_C039', 'S2_C040')): continue
    curve = runner.read(r['curves_path'])['selection']
    observations.append({'experiment': r['experiment_id'], 'fold': r['split'], 'settings': r['selected_settings'],
        'first_curve': curve[0], 'last_curve': curve[-1], 'train_metrics': r['metrics']['train_full'],
        'selection_metrics': r['metrics']['select_full'], 'outer_metrics': r['metrics']['test_full']})
runner.save(ROOT/'B05_FEEDBACK_REVIEW.json', {'time': runner.now().isoformat(), 'summaries': rows, 'representative_curves': observations,
    'diagnosis': ['Conditional scale/Student-t supervision does not recover a useful center; training likelihood and Time error improve while selection error rises.',
                  'LAD neural control also overfits. No deeper/longer/larger student-t or residual MLP sweep.',
                  'Actual crossfit sensitivities and raw residual trees both choose exact parent on all three selection splits; query targets were not used. Do not repeat this tree representation recipe.',
                  'A new starting point is a globally smooth direct duration function: train-fitted cubic field functions and low-rank all-pair interactions. This differs from previous parent residual spline LAD and existing additive neural predeclared product channels.',
                  'The attention variant gates the low-rank pair contributions using current nominal/field tokens, never invented sample sequences. Compare same-fold additive and ungated factor controls.'],
    'official_score_used': False, 'unseen_confirmation_used': False, 'historical_development_reused': True})
observed = [s['experiment_id'] for s in summary['summaries']]
experiments = []
for i, (eid, rank, attention) in enumerate([('S2_C041_DirectAdditiveSplineControl', 0, False),
                                         ('S2_C042_DirectLowRankSplinePairs', 3, False),
                                         ('S2_C043_AttentionGatedSplinePairs', 3, True)]):
    edits = ['origin/direct_duration_function', 'representation/train_fitted_field_splines']
    if rank: edits = ['origin/direct_duration_function', 'interactions/all_field_low_rank_pairs' + ('_attention_gated' if attention else '')]
    experiments.append({'experiment_id': eid, 'mechanism_id': eid, 'family': 'direct_spline_factors',
        'parent_id': 'canonical_fixed_T2_seven_network_v1', 'mechanism_parent_experiment': 'S2_C038_PhysicalLADNeuralControl',
        'config': {'family': 'direct_spline_factors', 'rank': rank, 'attention': attention, 'max_epochs': 1200, 'task_weights': [0, 1]},
        'folds': ['dev0', 'dev1', 'dev2'], 'seeds': [261001],
        'hypothesis': 'Smooth direct duration learning with low-rank learned cross-field functions can retain global signal without fitting independent T2 residual noise.',
        'structural_edit': '; '.join(edits), 'component_edits': edits, 'tags': ['attention' if attention else 'direct_function', 'structural_new_origin'],
        'priority': i, 'experiment_order': 41+i, 'estimated_cost_seconds': 400,
        'observed_history_ids': observed, 'external_evidence_refs': ['B05_FEEDBACK_REVIEW.json'],
        'claims_scope': 'LOCAL ONLY; reused dev; changed function class and origin, not a proven performance improvement or full Dream-RSI implementation'})
runner.save(ROOT/'proposals/B06_direct_smooth_function_pairs.json', {'batch': 'S2_B06', 'created_at': runner.now().isoformat(), 'experiments': experiments})
state = runner.read(ROOT/'SUPERVISOR_STATE.json')
terminal = [p.stem for p in (ROOT/'status').glob('*.json') if runner.read(p)['status'] == 'completed']
state.update(reviewed_jobs=sorted(set(state['reviewed_jobs']+terminal)), latest_review='B05_FEEDBACK_REVIEW.json',
             status='B06_TESTED_READY_TO_QUEUE', research_state='B06_TESTED_READY_TO_QUEUE', training_is_not_currently_running=True)
runner.save(ROOT/'SUPERVISOR_STATE.json', state)
print({'reviewed_jobs': len(state['reviewed_jobs']), 'new_experiments': [e['experiment_id'] for e in experiments]})
