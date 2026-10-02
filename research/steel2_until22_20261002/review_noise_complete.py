"""Bind the last paired-noise outcome and complete its exact mechanism contrast."""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
from controller import save
from review_interaction_gp_partial import digest

ROOT = Path(__file__).resolve().parent


def main():
    dest = ROOT / 'REVIEW_15E.json'
    if dest.exists():
        raise FileExistsError('Immutable review exists')
    path = ROOT / 'results/E265_CorrelatedNoiseControl__dev2.json'
    value = json.loads(path.read_text('utf-8'))
    if value['status'] != 'completed':
        raise ValueError('Incomplete actual paired-noise result')
    cp = Path(value['curves_path'])
    curves = json.loads(cp.read_text('utf-8'))
    traces = []
    for stage in ('selection', 'refit'):
        for row in curves[stage]:
            trace = row['joint_optimizer_trace']
            loss = [z['log_marginal_loss'] for z in trace if 'log_marginal_loss' in z]
            noise = np.asarray(row['learned_observation_covariance'])
            traces.append(dict(stage=stage, first_objective=loss[0], last_objective=loss[-1],
                last_five_objectives=loss[-5:], optimizer_status=trace[-1],
                B=row['learned_shared_output_covariance'], noise=noise.tolist(),
                learned_fit_observation_correlation=float(noise[0, 1] / np.sqrt(noise[0, 0] * noise[1, 1])),
                joint_parameter_vector=row['joint_parameter_vector'], query_noise_covariance=False))
    contrasts = []
    for fold in ('dev0', 'dev1', 'dev2'):
        paths = [ROOT / 'results' / f'{eid}__{fold}.json' for eid in
                 ('E265_CorrelatedNoiseControl', 'E264_DiagonalLatentControl')]
        a, b = [json.loads(p.read_text('utf-8')) for p in paths]
        for key in ('dataset_sha256', 'protocol_sha256', 'parent_recipe_hash', 'source_hash', 'seed'):
            if a[key] != b[key]:
                raise ValueError('Unmatched paired-noise control')
        contrasts.append(dict(fold=fold, noise_delta_vs_matched_W07=a['score_delta_vs_same_local_parent'],
            noise_minus_diagonal=a['metrics']['score'] - b['metrics']['score'],
            iron_contribution=50 * (b['metrics']['wmape_iron'] - a['metrics']['wmape_iron']),
            time_contribution=50 * (b['metrics']['wmape_time'] - a['metrics']['wmape_time']),
            input_hashes=[digest(p) for p in paths]))
    review = dict(time=datetime.now(timezone.utc).isoformat(), batch=15,
        status='COMPLETE: all nine functional, diagonal and paired-noise outcomes read',
        earlier_review_sha256=digest(ROOT / 'REVIEW_15D.json'),
        observed=[dict(job_id=value['job_id'], source_hash=value['source_hash'],
            result_sha256=digest(path), curves_sha256=digest(cp),
            delta=value['score_delta_vs_same_local_parent'], metrics=value['metrics'],
            parent_metrics=value['parent_metrics'], train_metrics=value['train_metrics'],
            selection_metrics=value['selection_metrics'], dataset_sha256=value['dataset_sha256'],
            protocol_sha256=value['protocol_sha256'], parent_recipe_hash=value['parent_recipe_hash'],
            actual_joint_optimization=traces, same_checkpoint_steps=value['same_checkpoint_steps'])],
        exact_mechanism_controls=contrasts,
        findings=[
            'The last noise control loses matchedW07(-.127808), with train96.6066/query96.1863. Both targets remain worse thanW07. All nine batch15 final predictors lose their matching local parent.',
            'Noise versus exact diagonal controls is mixed(-.006793/+.016732/-.000906). Iron improves3/3, but Time worsens3/3. This is target-specific mechanism evidence, not a reliable W07-beating candidate; substituting W07 Time would still retain a parent-losing Iron column.',
            'Last selection/refit joint objectives fall711.660->-54.974 and736.187->-139.018, both hit45. Noise correlations .422/.411 are active; functional mixing is zero in this arm. Fit covariance and likelihood gains do not establish physical noise provenance or predictive improvement.',
            'Retire unchanged joint-function and paired-noise recipes without a bound, iteration or seed sweep. Batch16 already changes observation inference and is running with six frozen Time/dual MAP jobs; no outcome is inferred before they finish.',
            'At the next actual MAP result inspect its primal/dual convergence and physical target errors against exact samefoldE262 andW07. Only if valid negative, distinguish log-loss mismatch from covariance/mean bias before proposing physical-unit LAD or a different origin. This conditional idea is not implemented or queued.'
        ], limitations=dict(LOCAL_ONLY=True, reused_dev=True, official_scores_used=False,
                            no_untouched_confirm=True))
    with dest.open('x', encoding='utf-8') as f:
        json.dump(review, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    ledger = json.loads((ROOT / 'reviewed_jobs.json').read_text('utf-8'))
    if value['job_id'] not in ledger:
        ledger.append(value['job_id'])
    save(ROOT / 'reviewed_jobs.json', ledger)
    print(json.dumps(dict(reviewed=len(ledger), exact_noise_controls=contrasts)))


if __name__ == '__main__':
    main()
