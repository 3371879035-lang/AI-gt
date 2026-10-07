"""Independent read-only audit; never changes the running v1 policy/snapshot."""
from pathlib import Path
import json,hashlib
import numpy as np
from policy import paired_noise

ROOT=Path(__file__).resolve().parent


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    groups={};rows=[]
    for path in sorted((ROOT/'deep_run/results').glob('*/RESULT.json')):
        result=read(path)
        if result.get('stage')!='inner' or not result.get('inner_loss_path'):continue
        base=result['id'].rsplit('__to',1)[0]
        groups.setdefault(base,[]).append((result,path))
    for base,segments in groups.items():
        segments.sort(key=lambda pair:pair[0]['completed_steps'])
        for (previous,pp),(current,cp) in zip(segments,segments[1:]):
            a=np.load(previous['inner_loss_path'],allow_pickle=False)
            b=np.load(current['inner_loss_path'],allow_pickle=False)
            if not np.array_equal(a['query_ids'],b['query_ids']):raise ValueError('Different own-inner rows')
            if previous['data_sha256']!=current['data_sha256'] or previous['sources']!=current['sources']:raise ValueError('Different paired identity')
            adjacent=paired_noise(b['normalized_loss'],a['normalized_loss'])
            parent=paired_noise(b['normalized_loss'],b['parent_normalized_loss'])
            actual=current['inner_score']-previous['inner_score']
            if abs(adjacent['gain']-actual)>1e-8:raise ValueError('Paired gain disagrees with saved metric')
            rows.append(dict(job=base,previous_result=str(pp),current_result=str(cp),
                previous_result_sha256=sha(pp),current_result_sha256=sha(cp),
                old_completed=previous['completed_steps'],new_completed=current['completed_steps'],
                old_selected=previous['selected_steps'],new_selected=current['selected_steps'],
                actual_selected_score_gain=actual,parent_band=parent['band'],adjacent_band=adjacent['band'],
                ratio_parent_to_adjacent_band=parent['band']/adjacent['band'] if adjacent['band']>0 else None,
                scope='selected-incumbent comparison only, not current/latest training checkpoint'))
    # Numeric counterexample establishes the mismatch without claiming actual
    # future checkpoint noise or touching the active study's decisions.
    rng=np.random.default_rng(17);reference=np.ones((100,2))
    candidate=reference+.2+.1*rng.normal(size=(100,2));previous=candidate+.005
    parent=paired_noise(candidate,reference);adj=paired_noise(candidate,previous)
    finite=[r for r in rows if r['adjacent_band']>0]
    report=dict(status='independent_read_only_risk_assessment_not_deployed',
        running_policy_source_sha256=sha(ROOT/'policy.py'),running_controller_sha256=sha(ROOT/'controller.py'),
        actual_completed_adjacent_pairs=len(rows),actual_pairs=rows,
        actual_median_parent_band=float(np.median([r['parent_band'] for r in rows])) if rows else None,
        actual_median_adjacent_selected_band=float(np.median([r['adjacent_band'] for r in rows])) if rows else None,
        actual_median_ratio_on_positive_adjacent_band=float(np.median([r['ratio_parent_to_adjacent_band'] for r in finite])) if finite else None,
        numeric_counterexample=dict(parent_band=parent['band'],adjacent_gain=adj['gain'],adjacent_band=adj['band']),
        finding='V1 passes candidate-versus-T2 sampling band into plateau-new-high threshold. This is not the uncertainty of checkpoint gain, and can be larger or smaller; it may incorrectly discount continued learning.',
        risk_limitation='No evidence that the active job has already been pruned incorrectly; cold grace and four post-grace points still protect current early rungs.',
        proposed_independent_v2=[
            'Persist latest-checkpoint own-inner per-row losses alongside selected-incumbent losses at every evaluated checkpoint, with own-inner IDs and data/source hashes.',
            'For plateau-new-high compare the completed latest checkpoint to the frozen best checkpoint from before the patience window on the exact same IDs; compute paired delta and paired sampling band.',
            'Use candidate-versus-parent band only when judging candidate strength relative to the parent, not to decide training plateau.',
            'Keep selected-incumbent and latest-checkpoint measurements separate; equal selected models have zero adjacent band but say nothing about the later raw training state.',
            'Before any future deployment validate score/band reconstruction, then independently freeze v2 worker plus controller; do not patch active v1 source or rewrite its history.',
            'Record the same reused-selection/correlated-view limitations and separately calibrate actual repeat-run variability if budget permits.'
        ],running_frozen_sources_or_decisions_changed=False,new_training_started=False,
        independent_training_noise_calibrated=False,official_outer_or_confirmation_data_used=False)
    (ROOT/'NOISE_SCOPE_REVIEW_V2.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('actual_completed_adjacent_pairs','actual_median_parent_band','actual_median_adjacent_selected_band','actual_median_ratio_on_positive_adjacent_band','numeric_counterexample')},indent=2))


if __name__=='__main__':main()
