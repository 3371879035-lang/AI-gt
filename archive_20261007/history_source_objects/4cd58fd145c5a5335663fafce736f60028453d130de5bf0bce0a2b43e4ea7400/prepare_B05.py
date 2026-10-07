"""Review B04 curves and change supervision/representation, with paired controls."""
from pathlib import Path
import runner
ROOT = Path(__file__).resolve().parent
summary = runner.read(ROOT/'LOCAL_SUMMARY.json')
rows = [s for s in summary['summaries'] if s['experiment_id'].startswith(('S2_C035', 'S2_C036'))]
if len(rows) != 2 or not all(s['completed'] for s in rows): raise ValueError('Missing completed B04')
curve_reviews = []
for p in sorted((ROOT/'results').glob('S2_C03[56]*.json')):
    r = runner.read(p); curves = runner.read(r['curves_path'])
    curve_reviews.append({'experiment': r['experiment_id'], 'fold': r['split'], 'selected_settings': r['selected_settings'],
                         'selection_trials': curves['selection'], 'train_full': r['metrics']['train_full'],
                         'outer_full': r['metrics']['test_full'], 'delta': r['metrics']['score_delta_vs_same_local_parent']})
review = {'time': runner.now().isoformat(), 'completed_B04': rows, 'curve_reviews': curve_reviews,
          'diagnosis': ['A correlated common residual in training OOF does not imply a learnable conditional direction: rank-one selects exact parent in two folds.',
                        'Rank-two has mixed tiny held-out gains and remains below rebuilt W07b. No extra seeds or kernel penalty sweep for this recipe.',
                        'B05 changes supervision to conditional Student-t location/scale vs physical LAD, and changes representation to actual auxiliary field Jacobians vs raw-field tree control.',
                        'Auxiliary teacher models must be trained from scratch inside the current partition. No canonical learned fold teachers exist in copied parent arrays; derivatives cannot be inferred from those arrays.',
                        'Auxiliary OOF features average two row-excluding teachers; query features average six training-only teachers. This distribution difference is a research limitation.'],
          'official_score_used': False, 'reused_development_partitions': True}
runner.save(ROOT/'B04_FEEDBACK_REVIEW.json', review)
observed = [s['experiment_id'] for s in summary['summaries']]
experiments = []
specs = [('S2_C037_ConditionalStudentTResidual', 'center_scale_residual', {'objective': 'student_t', 'task_weights': [0, 1], 'max_epochs': 160},
          'Separately learn conditional error center and scale with heavy-tail supervision; select only by actual Time WMAPE.', ['objective/heteroscedastic_student_t', 'head/conditional_center_scale']),
         ('S2_C038_PhysicalLADNeuralControl', 'center_scale_residual', {'objective': 'lad', 'task_weights': [0, 1], 'max_epochs': 160},
          'Same neural residual origin and readout, actual physical LAD supervision instead of likelihood.', ['objective/physical_LAD_control']),
         ('S2_C039_CrossfitFieldSensitivity', 'crossfit_sensitivity', {'use_sensitivity': True, 'teacher_epochs': 120, 'max_iterations': 400, 'task_weights': [0, 1]},
          'Field-coordinate sensitivity of row-excluding auxiliary models can expose missing nonlinear error direction without compressing T2.', ['representation/actual_field_jacobian', 'teacher/row_excluding_auxiliary']),
         ('S2_C040_RawResidualTreeControl', 'crossfit_sensitivity', {'use_sensitivity': False, 'max_iterations': 400, 'task_weights': [0, 1]},
          'Same residual tree with raw fields only isolates the sensitivity representation effect.', ['representation/raw_field_tree_control'])]
for order, (eid, family, config, hypothesis, edits) in enumerate(specs):
    experiments.append({'experiment_id': eid, 'mechanism_id': eid, 'family': family,
        'parent_id': 'canonical_fixed_T2_seven_network_v1', 'mechanism_parent_experiment': 'S2_C036_CommonPlusContrastResidual',
        'config': {'family': family, **config}, 'folds': ['dev0', 'dev1', 'dev2'], 'seeds': [261001],
        'hypothesis': hypothesis, 'structural_edit': '; '.join(edits), 'component_edits': edits,
        'tags': ['changed_supervision' if family == 'center_scale_residual' else 'changed_representation'],
        'priority': order, 'experiment_order': 37+order, 'estimated_cost_seconds': 600 if order == 2 else 180,
        'observed_history_ids': observed, 'external_evidence_refs': ['B04_FEEDBACK_REVIEW.json'],
        'claims_scope': 'LOCAL ONLY; reused development partitions; actual auxiliary derivatives, not deployed/canonical teacher derivatives; no independent-world claim'})
runner.save(ROOT/'proposals/B05_changed_supervision_and_sensitivity.json', {'batch': 'S2_B05', 'created_at': runner.now().isoformat(), 'experiments': experiments})
state = runner.read(ROOT/'SUPERVISOR_STATE.json')
terminal = [p.stem for p in (ROOT/'status').glob('*.json') if runner.read(p)['status'] == 'completed']
state.update(reviewed_jobs=sorted(set(state['reviewed_jobs']+terminal)), latest_review='B04_FEEDBACK_REVIEW.json', research_state='B05_TESTED_FROZEN_QUEUED')
runner.save(ROOT/'SUPERVISOR_STATE.json', state)
print({'reviewed_jobs': len(state['reviewed_jobs']), 'new_experiments': [e['experiment_id'] for e in experiments]})
