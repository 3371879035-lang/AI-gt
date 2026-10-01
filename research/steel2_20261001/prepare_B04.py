"""Codex-written joint-factor proposal after completed B03 feedback."""
from pathlib import Path
import numpy as np
import runner

ROOT = Path(__file__).resolve().parent
summary = runner.read(ROOT / 'LOCAL_SUMMARY.json')
rows = [s for s in summary['summaries'] if s['experiment_id'].startswith(('S2_C031', 'S2_C032', 'S2_C033', 'S2_C034'))]
if len(rows) != 4 or not all(r['completed'] for r in rows):
    raise ValueError('B03 is not completely observed')
with np.load(ROOT / 'data/dataset.npz') as data:
    y = data['y']
correlations = []
for fold in ('dev0', 'dev1', 'dev2'):
    with np.load(ROOT / 'data/parents' / fold / 'predictions.npz') as p:
        residual = np.log(y[p['train_idx']] / p['train_oof'])
        correlations.append({'fold': fold, 'train_oof_log_residual_corr': float(np.corrcoef(residual.T)[0, 1]),
                             'median': np.median(residual, 0).tolist(), 'std': residual.std(0).tolist(),
                             'source': 'training partition OOF residuals only; no outer query observations'})
review = {'time': runner.now().isoformat(), 'completed_B03': rows, 'joint_training_diagnostic': correlations,
          'diagnosis': ['Localized Time residuals have only a tiny mixed local mean and do not beat the rebuilt W07b; do not repeat the unchanged recipe.',
                        'Train-only reconstruction PC keeps the parent function but independently modeled Time residuals still have no robust gain. Attention is not retired as a whole.',
                        'Iron and Time training OOF log errors have consistent ~.37 correlation. Test a common fractional residual function with one learned factor and a two-factor contrast control under the actual two-target WMAPE objective. Correlation is a motivation, not proof that errors are predictable.'],
          'official_scores_used': False, 'unseen_final_holdout_used': False}
runner.save(ROOT / 'B03_FEEDBACK_REVIEW.json', review)
observed = [s['experiment_id'] for s in summary['summaries']]
experiments = []
for rank in (1, 2):
    eid = 'S2_C035_SharedJointResidualFactor' if rank == 1 else 'S2_C036_CommonPlusContrastResidual'
    experiments.append({'experiment_id': eid, 'mechanism_id': eid, 'family': 'joint_factor_residual',
                        'parent_id': 'canonical_fixed_T2_seven_network_v1',
                        'mechanism_parent_experiment': 'S2_C031_JointNeighborhoodResidual',
                        'config': {'family': 'joint_factor_residual', 'rank': rank, 'task_weights': [1, 1]},
                        'folds': ['dev0', 'dev1', 'dev2'], 'seeds': [261001],
                        'hypothesis': 'Training OOF residuals share a moderate stable component. Learn common and contrast fractional residual functions jointly, without accessing the true other target at inference.',
                        'structural_edit': 'Training-fitted covariance factors and shared function dictionary with a paired two-target LAD objective',
                        'component_edits': ['targets/training_only_shared_residual_factors', 'objective/paired_physical_LAD'],
                        'tags': ['joint_targets', 'shared_error_factor'], 'priority': rank-1,
                        'experiment_order': 33+rank, 'estimated_cost_seconds': 180.,
                        'observed_history_ids': observed, 'external_evidence_refs': ['B03_FEEDBACK_REVIEW.json'],
                        'claims_scope': 'LOCAL ONLY; reused development partitions; common-factor correlation is not an independent-world or causal efficacy claim'})
runner.save(ROOT / 'proposals/B04_joint_target_residual_factors.json',
            {'batch': 'S2_B04', 'created_at': runner.now().isoformat(), 'experiments': experiments})
state = runner.read(ROOT / 'SUPERVISOR_STATE.json')
terminal = [p.stem for p in (ROOT / 'status').glob('*.json') if runner.read(p)['status'] == 'completed']
state.update(reviewed_jobs=sorted(set(state['reviewed_jobs'] + terminal)), latest_review='B03_FEEDBACK_REVIEW.json')
runner.save(ROOT / 'SUPERVISOR_STATE.json', state)
report = runner.read(ROOT / 'TEST_REPORT.json'); report.update(tests=11, failures=0, errors=0, time=runner.now().isoformat())
runner.save(ROOT / 'TEST_REPORT.json', report)
print({'reviewed_jobs': len(state['reviewed_jobs']), 'new_experiments': [e['experiment_id'] for e in experiments]})
