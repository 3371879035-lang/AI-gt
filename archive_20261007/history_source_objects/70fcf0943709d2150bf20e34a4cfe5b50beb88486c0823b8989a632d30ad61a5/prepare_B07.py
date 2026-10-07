"""Read B06 curves; replace reconstruction energy with supervised joint density."""
from pathlib import Path
import runner
ROOT = Path(__file__).resolve().parent
summary = runner.read(ROOT/'LOCAL_SUMMARY.json')
rows = [s for s in summary['summaries'] if s['experiment_id'].startswith(('S2_C041', 'S2_C042', 'S2_C043'))]
if len(rows) != 3 or not all(s['completed'] for s in rows): raise ValueError('B06 incomplete')
observations = []
for p in sorted((ROOT/'results').glob('*.json')):
    r = runner.read(p)
    if not r['experiment_id'].startswith(('S2_C041', 'S2_C042', 'S2_C043')): continue
    curves = runner.read(r['curves_path'])['selection']
    observations.append({'experiment': r['experiment_id'], 'fold': r['split'], 'settings': r['selected_settings'],
        'curve_checkpoints': [curves[0], curves[len(curves)//2], curves[-1]], 'train_metrics': r['metrics']['train_full'],
        'outer_metrics': r['metrics']['test_full'], 'outer_delta': r['metrics']['score_delta_vs_same_local_parent']})
runner.save(ROOT/'B06_FEEDBACK_REVIEW.json', {'time': runner.now().isoformat(), 'summaries': rows, 'representative_curves': observations,
    'diagnosis': ['Additive direct functions cannot model the full duration signal: training MAE remains ~7.5 versus parent ~4.7 seconds. Three selection folds retain parent.',
                  'All-pair factors remove much of the training deficit, reaching ~3 seconds, but selection full-function MAE increases after early learning. Only one fold selects a .25 mixture; aggregate improvement ~.00034 points is not reliable learning.',
                  'Attention gating worsens the held-out local result. Do not increase factor rank, epoch count, or sweep gates for this recipe.',
                  'Earlier PC reconstructed inputs and learned compatibility indirectly. B07 changes the energy supervision itself: estimate joint residual density by training-only noise contrast, then jointly infer unknown targets and an input-anchored latent.',
                  'Keep independent and Attention encoders as parallel mechanisms; identical-density marginal-median readout isolates PC mode vs metric-optimal median. Prior covariance/coordinate/noise all fitted to training rows only.',
                  'Reference samples are density-estimation noise, not external labeled data or invented observations. No query target is used; Iron remains unobserved and is marginalized/inferred, not supplied as truth.'],
    'official_score_used': False, 'unseen_confirmation_used': False, 'historical_development_reused': True})
observed = [s['experiment_id'] for s in summary['summaries']]
experiments = []
for i, (eid, attention, readout) in enumerate([('S2_C044_AttentionJointDensityPC', True, 'pc_mode'),
                                             ('S2_C045_IndependentJointDensityPC', False, 'pc_mode'),
                                             ('S2_C046_AttentionJointDensityMedian', True, 'marginal_median')]):
    edits = ['supervision/joint_residual_noise_contrast', 'inference/' + ('joint_latent_target_PC' if readout == 'pc_mode' else 'joint_density_marginal_median')]
    experiments.append({'experiment_id': eid, 'mechanism_id': eid, 'family': 'joint_density_coding',
        'parent_id': 'canonical_fixed_T2_seven_network_v1', 'mechanism_parent_experiment': 'S2_C043_AttentionGatedSplinePairs',
        'config': {'family': 'joint_density_coding', 'attention': attention, 'readout': readout, 'max_epochs': 200, 'pc_steps': 3, 'grid_points': 31, 'task_weights': [0, 1]},
        'folds': ['dev0', 'dev1', 'dev2'], 'seeds': [261001],
        'hypothesis': 'Direct density supervision can teach target compatibility more usefully than reconstructing inputs; latent-target PC and marginal median test distinct readouts of the same energy.',
        'structural_edit': '; '.join(edits), 'component_edits': edits, 'tags': ['attention' if attention else 'independent', 'joint_PC' if readout == 'pc_mode' else 'density_readout_control'],
        'priority': i, 'experiment_order': 44+i, 'estimated_cost_seconds': 600,
        'observed_history_ids': observed, 'external_evidence_refs': ['B06_FEEDBACK_REVIEW.json'],
        'claims_scope': 'LOCAL ONLY; development reused; finite Codex-designed mechanism, not full-paper Dream-RSI/RRSI or arbitrary model-written source'})
runner.save(ROOT/'proposals/B07_supervised_joint_density_energy.json', {'batch': 'S2_B07', 'created_at': runner.now().isoformat(), 'experiments': experiments})
state = runner.read(ROOT/'SUPERVISOR_STATE.json')
terminal = [p.stem for p in (ROOT/'status').glob('*.json') if runner.read(p)['status'] == 'completed']
state.update(reviewed_jobs=sorted(set(state['reviewed_jobs']+terminal)), latest_review='B06_FEEDBACK_REVIEW.json', status='B07_TESTED_READY_TO_QUEUE', research_state='B07_TESTED_READY_TO_QUEUE')
runner.save(ROOT/'SUPERVISOR_STATE.json', state)
print({'reviewed_jobs': len(state['reviewed_jobs']), 'experiments': [e['experiment_id'] for e in experiments]})
