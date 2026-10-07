"""Explicitly admitted same-phase continuation of an unchanged frozen GAM engine.

No new source recipe, cold optimizer, automatic launch or query-label access.
The decision/admission files are created separately after real segment feedback.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '2'
from pathlib import Path
import argparse
import json
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'source'))
import worker as original
import torch
from state_tools import digest


def rooted(relative):
    p = (ROOT / relative).resolve()
    assert p.is_relative_to(ROOT.resolve()), 'File must stay in frozen task ROOT'
    return p


def point(e, f, q, out):
    p = original.save_point(e, f, q, out)
    p['name'] = f'M2_step{e.step:05d}'
    return p


def load_contract(decision_path):
    assert decision_path.resolve().is_relative_to((ROOT / 'continuation').resolve()), 'Decision in independent continuation directory'
    decision = original.read(decision_path)
    admission = original.read(ROOT / 'continuation' / 'ADMISSION.json')
    freeze = original.read(ROOT / 'FREEZE.json')
    freeze_hash = original.sha(ROOT / 'FREEZE.json')
    decision_hash = original.sha(decision_path)
    assert admission['pass'] is True
    assert admission['freeze_sha256'] == freeze_hash
    assert admission['decision_sha256'] == decision_hash
    assert admission['continuation_worker_sha256'] == original.sha(__file__)
    assert admission['source_sha256'] == freeze['source_sha256']
    assert admission['packet_sha256'] == freeze['packet_sha256']
    assert freeze['config']['phase'] == 'main' and freeze['config']['arm'] == 'M'
    assert decision.get('phase', 'main') == 'main' and decision.get('arm', 'M') == 'M'
    first, last = decision['from_step'], decision['to_step']
    assert type(first) is int and type(last) is int and 0 < first < last
    points = decision['checkpoints']
    assert isinstance(points, list) and points and all(type(x) is int for x in points)
    assert points == sorted(set(points)) and all(first < x <= last for x in points) and points[-1] == last
    wall = float(decision['wall_seconds'])
    assert 0 < wall < float('inf'), 'Explicit administrative wall allowance'
    origin = decision['origin_checkpoint']
    assert set(origin) == {'path', 'sha256'}
    origin_path = rooted(origin['path'])
    assert original.sha(origin_path) == origin['sha256'] == admission['origin_checkpoint_sha256']
    completed_path = rooted(decision.get('origin_completed_report', 'runs/M/COMPLETED.json'))
    audited_path = rooted(decision.get('origin_audit_report', 'runs/M/AUDIT_COMPLETED.json'))
    completed = original.read(completed_path)
    audited = original.read(audited_path)
    assert completed['status'] == 'COMPLETED' and completed['freeze_sha256'] == freeze_hash
    assert audited['pass'] is True and audited['freeze_sha256'] == freeze_hash
    assert audited['completed_report_sha256'] == original.sha(completed_path)
    origins = [p for p in completed['evaluations'] if p['step'] == first]
    assert len(origins) == 1 and origins[0]['checkpoint'] == origin, 'Actual saved completed origin'
    assert any(r['step'] == first and r['checkpoint_sha256'] == origin['sha256'] and
               r['saved_decode_exact'] is True and r['all_model_optimizer_RNG_restore_exact'] is True
               for r in audited['rows']), 'Actual independent saved origin audit'
    f, q = original.load(freeze)
    state = torch.load(origin_path, map_location='cpu', weights_only=False)
    assert state['computational_state']['step'] == first
    binding = {'freeze_sha256': freeze_hash, 'decision_sha256': decision_hash,
               'admission_sha256': original.sha(ROOT / 'continuation' / 'ADMISSION.json'),
               'continuation_worker_sha256': original.sha(__file__),
               'origin_checkpoint': origin,
               'origin_completed_report_sha256': original.sha(completed_path),
               'origin_audit_report_sha256': original.sha(audited_path)}
    return decision, freeze, f, q, state, binding


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'audit'])
    ap.add_argument('--decision', required=True, help='JSON path; absolute or relative to frozen ROOT')
    args = ap.parse_args()
    decision_path = Path(args.decision)
    if not decision_path.is_absolute(): decision_path = rooted(args.decision)
    out = ROOT / 'continuation' / 'run'
    out.mkdir(parents=True, exist_ok=True)
    driver = out / (args.mode + '_DRIVER.json')
    assert not driver.exists(), 'Finite action already launched; no implicit relaunch'
    original.write(driver, original.identity())
    start = time.time()
    try:
        decision, freeze, f, q, origin_state, binding = load_contract(decision_path)
        first, last = decision['from_step'], decision['to_step']
        e = original.make_engine(f, freeze, last)
        e.restore(origin_state, first)
        assert e.step == first and e.counts['updates'] == first
        assert digest(e.computational_state()) == digest(origin_state['computational_state'])
        if args.mode == 'train':
            started = time.monotonic()
            deadline = started + float(decision['wall_seconds'])
            points = []
            original.write(out / 'STATE.json', {'status': 'running', 'step': e.step,
                           'from_step': first, 'to_step': last, 'counts': dict(e.counts),
                           'completed_points': [], 'binding': binding,
                           'cold_restart': False, 'origin_restore_exact': True})
            with (out / 'EVENTS.jsonl').open('x', encoding='utf-8') as log:
                def suspend_if_wall_cap():
                    if time.monotonic() < deadline: return False
                    log.flush()
                    path = out / 'SUSPENDED.pt'
                    assert not path.exists(), 'No suspended state overwrite'
                    torch.save(e.snapshot(), path)
                    status = {'status': 'SUSPENDED_WALL_CAP', 'reason': 'Administrative cap, not model failure',
                              'step': e.step, 'from_step': first, 'to_step': last, 'counts': dict(e.counts),
                              'actual_segment_updates': e.step - first,
                              'completed_points': [p['step'] for p in points],
                              'evaluations': points, 'snapshot': original.bound_file(path),
                              'binding': binding, 'freeze_sha256': binding['freeze_sha256'],
                              'events_sha256': original.sha(out / 'EVENTS.jsonl'),
                              'scientific_completion': False, 'eligible_for_scoring': False,
                              'automatic_restart_allowed': False}
                    original.write(out / 'STATE.json', status)
                    original.write(out / 'SUSPENDED.json', status)
                    return True
                while e.step < last:
                    if suspend_if_wall_cap(): return
                    event = e.update()
                    log.write(json.dumps(event, ensure_ascii=False) + '\n')
                    if suspend_if_wall_cap(): return
                    if e.step in decision['checkpoints']:
                        log.flush()
                        points.append(point(e, f, q, out))
                        original.write(out / 'STATE.json', {'status': 'running', 'step': e.step,
                              'last_event': event, 'from_step': first, 'to_step': last,
                              'completed_points': [p['step'] for p in points], 'counts': dict(e.counts),
                              'actual_segment_updates': e.step - first, 'binding': binding,
                              'seconds': time.time() - start})
                if suspend_if_wall_cap(): return
            torch.cuda.synchronize()
            report = {'status': 'COMPLETED', 'arm': 'M', 'phase': 'main',
                      'from_step': first, 'to_step': last, 'science_updates': last - first,
                      'actual_segment_updates': last - first, 'cumulative_updates': e.step,
                      'freeze_sha256': binding['freeze_sha256'], 'binding': binding,
                      'evaluations': points, 'counts': dict(e.counts),
                      'events_sha256': original.sha(out / 'EVENTS.jsonl'), 'seconds': time.time() - start,
                      'wall_seconds': decision['wall_seconds'], 'elapsed_training_wall_seconds': time.monotonic() - started,
                      'max_allocated_GPU_bytes': torch.cuda.max_memory_allocated(),
                      'query_truth_present': False, 'cold_restart': False, 'origin_restore_exact': True}
            original.write(out / 'COMPLETED.json', report)
            original.write(out / 'STATE.json', {'status': 'completed_pending_saved_audit', 'step': e.step,
                           'from_step': first, 'to_step': last, 'counts': dict(e.counts),
                           'completed_points': [p['step'] for p in points], 'binding': binding})
        else:
            report = original.read(out / 'COMPLETED.json')
            assert report['status'] == 'COMPLETED' and report['binding'] == binding
            assert report['from_step'] == first and report['to_step'] == last
            assert report['actual_segment_updates'] == report['science_updates'] == last - first
            assert report['cumulative_updates'] == last
            assert [p['step'] for p in report['evaluations']] == decision['checkpoints']
            checks = []
            for p in report['evaluations']:
                for key in ('checkpoint', 'fit_eval', 'query_prediction'):
                    assert original.sha(rooted(p[key]['path'])) == p[key]['sha256']
                state = torch.load(rooted(p['checkpoint']['path']), map_location='cpu', weights_only=False)
                e.restore(state, p['step'])
                before = digest(e.computational_state())
                assert before == p['computational_state_digest']
                sf = torch.load(rooted(p['fit_eval']['path']), map_location='cpu', weights_only=False)
                sq = torch.load(rooted(p['query_prediction']['path']), map_location='cpu', weights_only=False)
                assert set(sf) == set(sq) == {'ids', 'pred'}
                assert sf['ids'] == f['ids'] and sq['ids'] == q['ids']
                fp, qp = e.predict(f['raw22']), e.predict(q['raw22'])
                assert torch.equal(fp, sf['pred']) and torch.equal(qp, sq['pred'])
                assert original.fit_metrics(f['targets'], fp) == p['FIT']
                assert p['nonpositive_counts'] == {'FIT': (fp <= 0).sum(0).tolist(), 'query': (qp <= 0).sum(0).tolist()}
                assert p['candidate_valid_positive'] == bool((fp > 0).all() and (qp > 0).all())
                assert digest(e.computational_state()) == before and e.counts == p['counts']
                checks.append({'name': p['name'], 'step': p['step'], 'checkpoint_sha256': p['checkpoint']['sha256'],
                               'fit_eval_sha256': p['fit_eval']['sha256'], 'query_prediction_sha256': p['query_prediction']['sha256'],
                               'saved_decode_exact': True, 'all_state_unchanged': True,
                               'all_model_optimizer_RNG_restore_exact': True, 'FIT_metrics_exact': True})
            assert original.sha(out / 'EVENTS.jsonl') == report['events_sha256']
            events = [json.loads(v) for v in (out / 'EVENTS.jsonl').read_text(encoding='utf-8').splitlines()]
            assert [v['step'] for v in events] == list(range(first + 1, last + 1))
            for v in events:
                assert v['counts'] == {'updates': v['step'], 'FIT_row_exposures': 128 * v['step'], 'parameter_backward_calls': v['step']}
            original.write(out / 'AUDIT_COMPLETED.json', {'pass': True, 'freeze_sha256': binding['freeze_sha256'],
                           'binding': binding, 'rows': checks, 'query_truth_present': False,
                           'events_hash_exact': True, 'origin_restore_exact': True,
                           'completed_report_sha256': original.sha(out / 'COMPLETED.json'),
                           'seconds': time.time() - start, 'scientific_retraining_updates': 0,
                           'scope': 'All saved GPU decode/FIT_EVAL/model optimizer RNG and source/data; not full trajectory replay.'})
    except Exception as exc:
        original.write(out / (args.mode + '_FAILED.json'), {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
