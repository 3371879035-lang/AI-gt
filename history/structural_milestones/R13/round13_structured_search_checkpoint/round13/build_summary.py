"""Assemble the measured stage outcome without refitting or selecting models."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def main():
    generator = read('generator/generator_summary.json')
    calibration = read('calibration/summary.json')
    parity = read('parity/results_categorical_3_20261031/summary.json')
    parity_best = max(parity['scores'], key=lambda name: parity['scores'][name]['score'])
    summary = {
        'round': 13,
        'stage_goal': 96.45,
        'stretch_goal': 96.5,
        'official_goal': 96.6,
        'official_score': None,
        'submitted': False,
        'retained_candidate': generator['name'],
        'groups': generator['groups'],
        'partitions': generator['partitions'],
        'configuration': generator['config'],
        'all_partitions_improve_over_round12': generator['all_partitions_improve'],
        'selection_scope': generator['selection_scope'],
        'calibration_followup': {
            'score': calibration['metrics']['generator_latent10']['score'],
            'change_from_current': calibration['change_from_current'],
            'new_base_fits': calibration['fit_count'],
            'retained': False,
        },
        'parity_followup': {
            'categorical_spout_encoding_fixed': True,
            'best_variant': parity_best,
            'score': parity['scores'][parity_best]['score'],
            'baseline_score': parity['baseline']['score'],
            'summary': 'parity/results_categorical_3_20261031/summary.json',
            'retained': False,
        },
        'prediction_file': 'results/round13_research_predictions.csv',
        'export': read('results/export_verification.json'),
        'reproduction': read('results/reproduction_verification.json'),
        'candidate_replay': read('results/candidate_replay_verification.json'),
        'branch_evidence': {
            'generator': 'generator/generator_summary.json',
            'discrete_search': 'generator/discrete_audit.json',
            'parity': 'parity/verification.json',
            'latent_inputs': 'latent_inputs/verification.json',
            'symbolic': 'symbolic/verification_and_recurrence.json',
            'foundation': 'foundation/summary.json',
            'calibration': 'calibration/verification.json',
            'coupling_history': 'generator/coupling_audit.json',
        },
        'data_scope': {
            'training_rows': 2754,
            'test_rows': 548,
            'unlabeled_context_rows': 3302,
            'uses_validation_inputs_in_unlabeled_context': True,
            'uses_outer_validation_labels_in_corresponding_fit': False,
            'sample_id_or_row_order_predictors': False,
        },
        'status': 'Finished research round; both local mean thresholds remain unmet.',
    }
    (ROOT / 'results/round_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'groups': summary['groups'], 'official_score': None, 'submitted': False}))


if __name__ == '__main__':
    main()
