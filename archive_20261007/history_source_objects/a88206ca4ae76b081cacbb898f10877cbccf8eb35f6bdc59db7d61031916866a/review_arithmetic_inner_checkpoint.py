"""Record an inner-only supervisor review without promoting partial outer evidence."""
import sys
from pathlib import Path
from datetime import datetime
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import read, write, sha, alive

p = ROOT / 'arithmetic_origin_v33'
session = read(p / 'SESSION.json')
records = [read(q) for q in sorted((p / 'results').glob('inner_*/RESULT.json'))]
assert len(records) == 45
for name, digest in session['sources'].items():
    assert sha(Path(session['snapshot']) / name) == digest
rows = []
for fold in ('dev0', 'dev1', 'dev2'):
    own = [d for d in records if d['fold'] == fold]
    strong = max(d['metrics']['score'] for d in own if d['config']['method'] in ('t2_control', 'honest_forest'))
    for current, prior_phase, old in (
        ('T_magnitude_time', 'score_supervision_v6', 'P_magnitude_time'),
        ('T_magnitude_dual', 'score_supervision_v6', 'P_magnitude_dual'),
        ('E_direct_learned_periodic_attention', 'embedding_origin_v28', 'E_direct_learned_periodic_attention'),
        ('E_direct_learned_periodic_attention_pc', 'embedding_origin_v28', 'E_direct_learned_periodic_attention_pc'),
    ):
        now = p / 'results' / f'inner_{current}_{fold}'
        prior = ROOT / prior_phase / 'results' / f'inner_{old}_{fold}'
        a = np.load(now / 'prediction.npz', allow_pickle=False)
        b = np.load(prior / 'prediction.npz', allow_pickle=False)
        assert np.array_equal(a['prediction'], b['prediction'])
        assert np.array_equal(a['query_ids'], b['query_ids'])
        assert read(now / 'RESULT.json')['steps'] == read(prior / 'RESULT.json')['steps']
        assert read(now / 'CURVES.json') == read(prior / 'CURVES.json')
        if (prior / 'STAGES.json').exists():
            assert read(now / 'STAGES.json') == read(prior / 'STAGES.json')
    for d in own:
        if d['config']['method'] != 'arithmetic_attention':
            continue
        dest = p / 'results' / d['id']
        assert sha(dest / 'CURVES.json') == d['curves_sha256']
        assert sha(dest / 'STAGES.json') == d['stage_events_sha256']
        c, e = read(dest / 'CURVES.json'), read(dest / 'STAGES.json')
        assert len(e) == 120 and all(t['FIT_only'] for t in e)
        rows.append(dict(job=d['id'],fold=fold,selected=d['steps'],
            inner_delta_vs_actual_strong= d['metrics']['score'] - strong,
            trajectory=[dict(step=t['step'],FIT=t['training']['score'],selection=t['selection']['score']) for t in c],
            final_gradient_norms={k:e[-1][k] for k in ('numeric_gradient_norm','second_stream_gradient_norm','prompt_gradient_norm')},
            maximum_saturation=max(t['exp_saturation_fraction'] for t in c),
            maximum_floor=max(t['floor_fraction'] for t in c),
            final_energy_before=c[-1]['energy_before'],final_energy_after=c[-1]['energy_after'],
            final_PC_movement=c[-1]['PC_movement'],
            curves_sha256=d['curves_sha256'],stage_events_sha256=d['stage_events_sha256']))
replay = read(p / 'POLICY_REPLAY.json')
terminals = [dict(fold=w['fold'],static=w['static'][-1]['best'],learned=w['learned'][-1]['best']) for w in replay['worlds']]
assert all(x['static'] == x['learned'] for x in terminals)
review = dict(updated=datetime.now().astimezone().isoformat(),scope='inner checkpoint review only; full independent audit pending',
    completed_inner=45,new_inner=30,historical_controls=15,all_twelve_historical_full_trajectories_exact=True,
    rows=rows,actual_replay_terminal=terminals,policy_uplift_demonstrated=False,
    diagnosis=[
        'dev0 prompt-additive selected20 +0.02338743 and dev2 prompt-product selected20 +0.00639947 versus strongest actual inner parents; await frozen outer transfer.',
        'All five dev1 Time mechanisms choose zero; later FIT improvement and selection decline across Time curves indicate fitted residuals fail inner transfer.',
        'Direct mechanisms remain 1.4983 to 2.1783 points below strong inner controls, with mixed FIT adequacy; not proven solely overfitting.',
        'Second-stream and applicable prompt gradients, parameter and routing hashes change; exp saturation and floor are zero. PC reduces reconstruction energy, which does not prove generalization.',
        'Do not adjust epoch or mix from partial outer results; leave independently frozen refits running.'
    ],original_689_reward=False,official_reward=False,development_folds_reused=True,
    scientific_promotion=False,new_submission_created=False,registry_full_review_count_unchanged=True)
write(p/'INNER_CHECKPOINT_REVIEW.json',review)
reviewed = read(p/'reviewed_jobs.json')
reviewed.update(inner_checkpoint_reviewed=[d['id'] for d in records],inner_checkpoint_review_sha256=sha(p/'INNER_CHECKPOINT_REVIEW.json'),
    full_independent_review_completed=False)
write(p/'reviewed_jobs.json',reviewed)
live = read(p/'LIVE.json')
status = dict(updated=review['updated'],inner=45,outer=len(list((p/'results').glob('outer_*/RESULT.json'))),
    driver_alive=alive(read(p/'DRIVER.json')['identity']),workers=len(live['running']),queued=live['queued'],
    column_audit_alive=alive(read(ROOT/'column_origin_v32/AUDIT_DRIVER.json')['identity']),
    column_audit_completed=(ROOT/'column_origin_v32/AUDIT_COMPLETED.json').exists(),
    arithmetic_report_completed=(p/'REPORT.json').exists(),failures=len(list((p/'results').glob('*/FAILED.json'))))
write(ROOT/'HEARTBEAT_CHECK_1514.json',status)
print(status)
