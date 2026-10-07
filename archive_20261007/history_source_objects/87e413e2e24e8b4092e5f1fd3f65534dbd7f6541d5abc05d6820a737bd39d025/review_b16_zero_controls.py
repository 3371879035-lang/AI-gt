"""Record completed static controls separately from pending learned jobs."""
from pathlib import Path
import hashlib, json
from controller import read, save, now

ROOT = Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

rows = []
for fold in ('dev0', 'dev1'):
    job = 'WORLDJVP_M0_ZeroCommittee_' + fold
    rp = ROOT / 'results' / (job + '.json')
    r = read(rp)
    c = read(r['curves_path'])
    assert r['source_hash'] == '8312197c8dd5f5125d7877eed56611814b72b15ba8b89d0db279bae4e5176b6b'
    assert r['selected_settings']['stage'] == 0
    assert not r['outer_labels_used_for_selection']
    assert r['metrics']['wmape_iron'] == r['parent_metrics']['wmape_iron']
    assert sha(r['model_path']) == r['model_sha256']
    for stage in ('selection', 'refit'):
        assert len(c[stage]) == 3
        assert all(w['solver_certificate'] is None and w['beta_l2'] == 0 for w in c[stage])
        d = c[stage + '_diagnostics']
        assert d['separate_world_beta'] and not d['parameter_coordinates_mixed']
        assert d['teacher_labels_exclude_own_calibration']
    rows.append(dict(job_id=job, fold=fold, result_sha256=sha(rp),
        curves_sha256=sha(r['curves_path']), model_sha256=r['model_sha256'],
        score_delta_vs_matched_W07=r['score_delta_vs_same_local_parent'],
        outer=r['metrics'], inner=r['selection_metrics'], fit=r['train_metrics'],
        selected_settings=r['selected_settings'], seconds=r['seconds']))

save(ROOT / 'reviews/B16_ZERO_COMMITTEE_CONTROL_ROOT_REVIEW.json', dict(
    status='ROOT_READ_TWO_STATIC_CONTROLS_LEARNED_RESULTS_PENDING', time=now(),
    controls=rows, root_read_all_control_selection_refit_curves=True,
    findings='Zero controls retain three complete19 static teacher outputs, original Iron, and beta0 without derivative solves. dev0-0.004196089/dev1+0.003340613 local points reproduce the preexisting B12 committee pattern within prior documented numerical compatibility. No learned or official gain, new candidate or numeric policy reward is attributed to these controls.',
    learned_head_jobs='still_running_at_control_review', body_recipe='STOP_not_repeated',
    reused_development=True, official_scores_used=False, new_candidate=False))
reviewed = set(read(ROOT / 'reviewed_jobs.json', []))
reviewed.update(r['job_id'] for r in rows)
save(ROOT / 'reviewed_jobs.json', sorted(reviewed))
print(json.dumps(dict(controls_reviewed=2, total_reviewed=len(reviewed), learned_gain_unknown=True)))
