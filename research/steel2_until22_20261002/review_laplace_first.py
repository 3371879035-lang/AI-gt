"""Bind the first actual MAP outcome, not unfinished folds or arms."""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
from controller import save
from review_interaction_gp_partial import digest, optimizer_summary

ROOT = Path(__file__).resolve().parent


def main():
    dest = ROOT / 'REVIEW_16A.json'
    if dest.exists():
        raise FileExistsError('Immutable review exists')
    path = ROOT / 'results/E266_TimeLaplaceKernelMAP__dev0.json'
    v = json.loads(path.read_text('utf-8'))
    if v['status'] != 'completed':
        raise ValueError('Unfinished actual MAP outcome')
    cp = Path(v['curves_path']); curves = json.loads(cp.read_text('utf-8'))
    bp = ROOT / 'results/E262_UncenteredRoughControl__dev0.json'
    base = json.loads(bp.read_text('utf-8'))
    for key in ('dataset_sha256', 'protocol_sha256', 'parent_recipe_hash', 'seed'):
        if v[key] != base[key]:
            raise ValueError('Unmatched Gaussian control')
    pred = np.load(ROOT / 'artifacts' / v['job_id'] / 'predictions.npz')
    old = np.load(ROOT / 'artifacts' / base['job_id'] / 'predictions.npz')
    if not np.array_equal(pred['valid_idx'], old['valid_idx']):
        raise ValueError('Query identity differs')
    if not np.array_equal(pred['pred'][:, 0], old['pred'][:, 0]):
        raise ValueError('Time-only inference changed Iron')
    map_traces = []
    for stage in ('selection', 'refit'):
        for row in curves[stage]:
            for target in row['laplace_map_traces']:
                t = target['trace']
                map_traces.append(dict(stage=stage, target=target['target'], inference=target['inference'],
                    first_iterations=t[:2], last_iterations=t[-6:],
                    covariance_parameters_unchanged=target['covariance_parameters_unchanged']))
    review = dict(time=datetime.now(timezone.utc).isoformat(), batch=16,
        status='PARTIAL: one of six; other folds and dual arm unfinished at inspection',
        observed=[dict(job_id=v['job_id'], source_hash=v['source_hash'], result_sha256=digest(path),
            curves_sha256=digest(cp), delta=v['score_delta_vs_same_local_parent'], metrics=v['metrics'],
            parent_metrics=v['parent_metrics'], train_metrics=v['train_metrics'], selection_metrics=v['selection_metrics'],
            dataset_sha256=v['dataset_sha256'], protocol_sha256=v['protocol_sha256'], parent_recipe_hash=v['parent_recipe_hash'],
            geometry_optimization=optimizer_summary(curves), actual_map_optimization=map_traces)],
        exact_gaussian_contrast=dict(control_sha256=digest(bp),
            map_minus_gaussian=v['metrics']['score']-base['metrics']['score'],
            train_map_minus_gaussian=v['train_metrics']['score']-base['train_metrics']['score'],
            iron_predictions_bitwise_equal=True,
            time_mean_absolute_motion=float(np.abs(pred['pred'][:, 1]-old['pred'][:, 1]).mean())),
        findings=[
            'First Time MAP losesW07(-.188994) and its exactGaussiancontrol(-.037096). Iron predictions are bitwise unchanged; the entire contrast isTime. Other folds/dual arm have not been inferred.',
            'Both actualADMM stages converge to declared primal/dual tolerances(180/174 iterations). Fit objectives fall3216.354->1166.566 and3925.254->1482.024. This negative cannot be dismissed as a stopped ADMM solver. Underlying Gaussian geometry fits remain capped45.',
            'Train score increases from96.7161 to96.8035 while query falls96.0924->96.0553. The actual correction is not inert, and a converged log-LAD objective does not resolve generalization. This does not prove one physical likelihood is correct.',
            'Retire further unchanged Time-log-MAP parameter/iteration/seed trials; already queued mechanism/fold contrasts run to completion. A distinct fit-bound W07 learned representation and physical OOF residual origin can be tested alongside these controls, rather than continuing the raw independent GP recipe.',
        ], limitations=dict(LOCAL_ONLY=True, reused_dev=True, official_scores_used=False,
            incomplete_batch=True, no_untouched_confirm=True, not_full_paper_Dream_RSI=True))
    with dest.open('x', encoding='utf-8') as f:
        json.dump(review, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'))
    if v['job_id'] not in ledger: ledger.append(v['job_id'])
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),contrast=review['exact_gaussian_contrast'])))


if __name__ == '__main__': main()
