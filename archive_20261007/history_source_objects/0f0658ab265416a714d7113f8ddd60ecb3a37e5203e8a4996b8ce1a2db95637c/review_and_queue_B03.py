"""Encode Codex's first feedback diagnosis; no automatic invented hypotheses."""
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import runner

ROOT = Path(__file__).resolve().parent
summary = json.loads((ROOT / 'LOCAL_SUMMARY.json').read_text('utf-8'))
observed = sorted({p.name.split('__')[0] for p in (ROOT / 'results').glob('*.json')})
rows = []
for path in sorted((ROOT / 'results').glob('*.json')):
    record = runner.read(path)
    row = {'experiment': record['experiment_id'], 'fold': record['split'],
           'dT2': record['metrics']['score_delta_vs_same_local_parent'],
           'record_sha256': runner.sha(path), 'selected_settings': record['selected_settings']}
    if record['family'] == 'frozen_energy':
        parent_id = record['mechanism_parent_experiment']
        candidates = [p for p in (ROOT / 'history/matched_precursors').glob('*/record.json')
                      if runner.read(p)['experiment_id'] == parent_id and runner.read(p)['split'] == record['split']]
        if len(candidates) != 1:
            raise ValueError('Actual local predecessor is missing or ambiguous')
        previous = runner.read(candidates[0])
        with np.load(record['predictions_path']) as current, np.load(previous['predictions_path']) as prior:
            for key in ('valid_idx', 'truth', 'parent'):
                if not np.array_equal(current[key], prior[key]):
                    raise ValueError('Historical comparison rows or reference changed')
        row['d_actual_local_precursor'] = (record['metrics']['test_full']['score']
                                         - previous['metrics']['test_full']['score'])
        row['precursor_source_hash'] = previous['source_hash']
        ablation = record['same_weights_step_ablation']
        row['K3_minus_K0'] = ablation['3']['metrics']['score'] - ablation['0']['metrics']['score']
        curves = runner.read(record['curves_path'])['selection']
        physical = [c for c in curves if c['phase'] == 'physical']
        row['physical_selection_start'] = physical[0]['selection_objective']
        row['physical_selection_last'] = physical[-1]['selection_objective']
    rows.append(row)

review = {'time': runner.now().isoformat(), 'local_only': True, 'rows': rows,
          'diagnosis': [
              'Frozen readout/target-head teacher compression still loses to the matched canonical T2; two folds choose zero physical epochs. Do not repeat this recipe with deeper layers, different rates or more seeds.',
              'K3 beats K0 at the same checkpoint by about .03-.08 score on the completed frozen-energy folds: the inverse mechanism moves usefully, but cannot recover the complete teacher function compression error.',
              'Orthogonal local cross functions do not beat additive control; all three internally choose the parent. This is negative evidence for this representation, not a proof that every residual learner fails.',
              'Next representation: jointly localized neighborhood functions, with nominal-spout conditional components; separate next supervision: train-only masked-input feature reconstruction, frozen encoder, exact T2 origin, and PC residual adaptation rather than complete teacher replacement.'
          ], 'next_batch': 'S2_B03', 'official_receipts_used_for_decision': False,
          'independent_unseen_world_claim': False}
runner.save(ROOT / 'FIRST_FEEDBACK_REVIEW.json', review)
state = runner.read(ROOT / 'SUPERVISOR_STATE.json', {})
terminal = [p.stem for p in (ROOT / 'status').glob('*.json') if runner.read(p)['status'] == 'completed']
state.update(status='RUNNING_WITH_FEEDBACK_PIVOT', reviewed_jobs=sorted(set(state.get('reviewed_jobs', []) + terminal)),
             baseline='Exact same-row fold-local T2 and separately rebuilt W07b', latest_review='FIRST_FEEDBACK_REVIEW.json')
runner.save(ROOT / 'SUPERVISOR_STATE.json', state)

common = {'parent_id': 'canonical_fixed_T2_seven_network_v1', 'seeds': [261001],
          'folds': ['dev0', 'dev1', 'dev2'], 'observed_history_ids': observed,
          'claims_scope': 'LOCAL ONLY; feedback-driven structural pivot; reused development partitions, not independent worlds',
          'external_evidence_refs': ['FIRST_FEEDBACK_REVIEW.json'], 'estimated_cost_seconds': 300.}
experiments = []
for i, nominal in enumerate((False, True)):
    eid = 'S2_C031_JointNeighborhoodResidual' if not nominal else 'S2_C032_NominalSpoutNeighborhoodResidual'
    experiments.append({**common, 'experiment_id': eid, 'mechanism_id': eid, 'family': 'kernel_residual',
                        'mechanism_parent_experiment': 'S2_C030_OrthogonalCrossResidual',
                        'config': {'family': 'kernel_residual', 'nominal_experts': nominal, 'task_weights': [0, 1]},
                        'tags': ['joint_functions', 'time_residual'], 'component_edits': ['representation/train_only_joint_landmarks'],
                        'hypothesis': 'Additive and a few orthogonal chemical crosses have no residual signal. Joint neighborhoods express interactions without prespecified pairs; nominal-spout components test a conditional rather than scalar geometry.',
                        'structural_edit': 'Train-only joint-feature kernel dictionary, optionally global plus nominal-spout residual functions',
                        'priority': i, 'experiment_order': 30+i})
for i, attention in enumerate((True, False)):
    eid = 'S2_C033_DenoisedAttentionAnchorPC' if attention else 'S2_C034_DenoisedIndependentAnchorPC'
    experiments.append({**common, 'experiment_id': eid, 'mechanism_id': eid, 'family': 'denoised_anchor_pc',
                        'mechanism_parent_experiment': 'S2_C025_AttentionFreezeEnergyReadout' if attention else 'S2_C026_PCFreezeEnergyReadout',
                        'config': {'family': 'denoised_anchor_pc', 'origin': 'parent', 'parent_context': False,
                                   'attention': attention, 'heads': 2, 'dim': 12, 'target_steps': 3,
                                   'task_weights': [0, 1], 'pretrain_epochs': 20, 'max_epochs': 80,
                                   'min_epochs': 15, 'eval_every': 5, 'patience': 25,
                                   'batch_size': 128, 'lr': .002, 'weight_decay': .01},
                        'tags': ['attention' if attention else 'independent_origin', 'predictive_coding', 'masked_reconstruction'],
                        'component_edits': ['supervision/train_input_reconstruction', 'representation/frozen_encoder', 'origin/exact_parent_residual'],
                        'hypothesis': 'Useful K3 corrections coexist with a large teacher-compression deficit. Preserve the exact parent origin; learn feature structure from unlabeled training inputs before adapting target/group heads on actual OOF residuals.',
                        'structural_edit': 'Train-only masked feature reconstruction, freeze encoder/decoder, parent-centered PC physical adaptation; no full-teacher distillation',
                        'priority': 2+i, 'experiment_order': 32+i})
runner.save(ROOT / 'proposals/B03_feedback_structural_pivot.json',
            {'batch': 'S2_B03', 'created_at': runner.now().isoformat(), 'experiments': experiments})
print(json.dumps({'reviewed_completed_jobs': terminal, 'next_configs': [e['experiment_id'] for e in experiments]}))
