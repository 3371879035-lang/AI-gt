"""Finite raw-feature GPU gate/train/saved-decoder audit; never opens query truth."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '2'
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
import numpy as np
import psutil
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'source'))
from log_engine import Engine
from state_tools import digest

torch.set_num_threads(2)
torch.set_num_interop_threads(2)
ROOT = Path(__file__).resolve().parents[2]
RUNROOT = ROOT / 'log_coordinate'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def identity():
    p = psutil.Process()
    return {'pid': p.pid, 'created': p.create_time(), 'exe': p.exe(), 'cmdline': p.cmdline()}


def bound_file(path):
    return {'path': Path(path).relative_to(ROOT).as_posix(), 'sha256': sha(path)}


def load(freeze):
    assert sha(ROOT / 'FREEZE.json') == freeze['original_freeze_sha256']
    for name, expected in freeze['original_source_sha256'].items():
        assert Path(name).name == name and sha(ROOT / 'source' / name) == expected, ('original source', name)
    for name, expected in freeze['source_sha256'].items():
        assert Path(name).name == name and sha(RUNROOT / 'source' / name) == expected, ('log source', name)
    original_report=read(ROOT / 'runs/M/COMPLETED.json')
    original_audit=read(ROOT / 'runs/M/AUDIT_COMPLETED.json')
    assert original_audit['pass'] and original_audit['completed_report_sha256']==sha(ROOT / 'runs/M/COMPLETED.json')
    assert original_report['freeze_sha256']==freeze['original_freeze_sha256']
    for point in original_report['evaluations']:
        for key in ('checkpoint','fit_eval','query_prediction'):
            assert sha(ROOT/point[key]['path'])==point[key]['sha256']
    assert sha(ROOT / 'runs/M/step00000.pt') == freeze['origin_checkpoint_sha256']
    for name, expected in freeze['packet_sha256'].items():
        assert Path(name).name == name and sha(ROOT / 'packets' / name) == expected, ('packet', name)
    assert set(freeze['packet_sha256']) == {'FIT.pt', 'QUERY_FEATURES.pt'}
    f = torch.load(ROOT / 'packets/FIT.pt', map_location='cpu', weights_only=False)
    q = torch.load(ROOT / 'packets/QUERY_FEATURES.pt', map_location='cpu', weights_only=False)
    assert set(f) == {'schema', 'scope', 'ids', 'raw22', 'category', 'targets', 'fit_units',
                      'transforms', 'target_log_mean', 'target_log_std', 'feature_names', 'target_names'}
    assert set(q) == {'schema', 'scope', 'ids', 'raw22', 'category', 'feature_names'}
    assert f['schema'] == 'raw22_FIT_v1' and q['schema'] == 'raw22_query_features_v1'
    assert f['scope'] == q['scope'] == freeze['scope'] == 'repeat_f0_inner'
    assert len(f['ids']) == len(set(f['ids'])) == 1468
    assert len(q['ids']) == len(set(q['ids'])) == 368 and not set(f['ids']) & set(q['ids'])
    assert f['feature_names'] == q['feature_names'] and len(f['feature_names']) == 22
    assert f['target_names'] == ['tap_iron', 'tap_time_len']
    for p in (f, q):
        assert p['raw22'].shape == (len(p['ids']), 22) and bool(torch.isfinite(p['raw22']).all())
        assert torch.equal(p['raw22'][:, 21].long(), p['category'].long())
        assert bool(((p['category'] == 0) | (p['category'] == 1)).all())
    assert f['targets'].shape == (1468, 2) and bool((f['targets'] > 0).all())
    assert bool(torch.isfinite(f['targets']).all()) and f['transforms']['FIT_only'] is True
    points = freeze['checkpoints']
    assert points == [0, 10, 25, 50, 100, 200, 350, 500]
    assert freeze['config']['seed'] == 742
    return f, q


def make_engine(f, freeze, cap):
    return Engine(f, config=freeze['config'], binding={
        'freeze_sha256': sha(RUNROOT / 'FREEZE.json'), 'scope': freeze['scope'],
        'packets': freeze['packet_sha256']}, max_updates=cap, device='cuda', origin_checkpoint=ROOT / 'runs/M/step00000.pt')


def fit_metrics(y, pred):
    errors = (pred.double() - y.double()).abs()
    wmape = errors.sum(0) / y.double().abs().sum(0)
    return {'wmape_iron': float(wmape[0]), 'wmape_time': float(wmape[1]),
            'mae_iron': float(errors[:, 0].mean()), 'mae_time': float(errors[:, 1].mean()),
            'local_score': float(100. - 50. * wmape.sum())}


def check_prediction(pred, rows):
    assert isinstance(pred, torch.Tensor) and pred.shape == (rows, 2)
    assert bool(torch.isfinite(pred).all())
    return pred.detach().cpu().clone()


def save_point(e, f, q, out):
    checkpoint = out / f'step{e.step:05d}.pt'
    fitfile = out / f'fit{e.step:05d}.pt'
    queryfile = out / f'query{e.step:05d}.pt'
    assert not any(p.exists() for p in (checkpoint, fitfile, queryfile)), 'No saved point overwrite'
    snapshot = e.snapshot()
    torch.save(snapshot, checkpoint)
    before = digest(e.computational_state())
    fp = check_prediction(e.predict(f['raw22']), len(f['ids']))
    qp = check_prediction(e.predict(q['raw22']), len(q['ids']))
    if e.step == 0:
        assert bool((fp > 0).all() and (qp > 0).all()), 'Declared initial physical output must be positive'
    assert digest(e.computational_state()) == before, 'Decode cannot change computational state'
    torch.save({'ids': f['ids'], 'pred': fp}, fitfile)
    torch.save({'ids': q['ids'], 'pred': qp}, queryfile)
    return {'name': f'L_step{e.step:05d}', 'arm': 'L', 'step': e.step,
            'checkpoint': bound_file(checkpoint), 'fit_eval': bound_file(fitfile),
            'query_prediction': bound_file(queryfile), 'FIT': fit_metrics(f['targets'], fp),
            'counts': dict(e.counts), 'computational_state_digest': before,
            'nonpositive_counts': {'FIT': (fp <= 0).sum(0).tolist(), 'query': (qp <= 0).sum(0).tolist()},
            'candidate_valid_positive': bool((fp > 0).all() and (qp > 0).all()),
            'saved_prediction_state_unchanged': True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['gate', 'gate_resume', 'train', 'audit'])
    ap.add_argument('--arm', choices=['L'], default='L')
    args = ap.parse_args()
    out = RUNROOT / ('engineering' if args.mode.startswith('gate') else 'runs') / args.arm
    out.mkdir(parents=True, exist_ok=True)
    driver = out / (args.mode + '_DRIVER.json')
    assert not driver.exists(), 'Finite action already launched; never blindly relaunch'
    write(driver, identity())  # Capture actual identity before checks or scientific work.
    start = time.time()
    try:
        freeze = read(RUNROOT / 'FREEZE.json')
        f, q = load(freeze)
        freeze_hash = sha(RUNROOT / 'FREEZE.json')
        if args.mode in ('gate', 'gate_resume'):
            e = make_engine(f, freeze, 3)
            if args.mode == 'gate_resume':
                e.restore(torch.load(out / 'step2.pt', map_location='cpu', weights_only=False), 2)
                event = e.update()
                write(out / 'RESUMED.json', {'state': digest(e.computational_state()), 'event': event})
                return
            initial = save_point(e, f, q, out)
            oldfit=torch.load(ROOT/'runs/M/fit00000.pt',map_location='cpu',weights_only=False)
            oldquery=torch.load(ROOT/'runs/M/query00000.pt',map_location='cpu',weights_only=False)
            assert oldfit['ids']==f['ids'] and oldquery['ids']==q['ids']
            assert torch.allclose(e.predict(f['raw22']),oldfit['pred'],rtol=1e-6,atol=1e-5)
            assert torch.allclose(e.predict(q['raw22']),oldquery['pred'],rtol=1e-6,atol=1e-5)
            events = [e.update(), e.update()]
            torch.save(e.snapshot(), out / 'step2.pt')
            events.append(e.update())
            terminal = digest(e.computational_state())
            result = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(Path(__file__).resolve()),
                                     'gate_resume', '--arm', args.arm], capture_output=True, text=True)
            (out / 'resume.stdout.log').write_text(result.stdout, encoding='utf-8')
            (out / 'resume.stderr.log').write_text(result.stderr, encoding='utf-8')
            assert result.returncode == 0, result.stderr
            assert read(out / 'RESUMED.json') == {'state': terminal, 'event': events[-1]}, 'Freshprocess 2-to-3 exact'
            qp = e.predict(q['raw22']); chunk = e.predict(q['raw22'], batch_size=37)
            assert torch.allclose(qp, chunk, rtol=1e-7, atol=1e-5), 'Query batch partition tolerance'
            write(out / 'GATE.json', {'pass': True, 'arm': args.arm, 'freeze_sha256': freeze_hash,
                  'initial_point': initial, 'events': events, 'runtime': e.runtime,
                  'freshprocess_restore_exact': True, 'query_group_decode_close': True,
                  'query_group_max_abs': float((qp - chunk).abs().max()),
                  'GPU_name': torch.cuda.get_device_name(), 'engineering_updates': 4,
                  'science_updates': 0, 'query_truth_present': False, 'seconds': time.time() - start})
        elif args.mode == 'train':
            gate = read(RUNROOT / 'engineering/L/GATE.json')
            admission = read(RUNROOT / 'ADMISSION.json')
            assert gate['pass'] is True and gate['freeze_sha256'] == freeze_hash
            assert admission['pass'] is True and admission['freeze_sha256'] == freeze_hash
            wall_seconds = float(freeze['config']['wall_seconds'])
            assert np.isfinite(wall_seconds) and wall_seconds > 0
            train_start = time.monotonic()
            deadline = train_start + wall_seconds
            e = make_engine(f, freeze, freeze['checkpoints'][-1])
            points = [save_point(e, f, q, out)]
            with (out / 'EVENTS.jsonl').open('x', encoding='utf-8') as log:
                def suspend_if_wall_cap():
                    if time.monotonic() < deadline:
                        return False
                    log.flush()
                    suspended = out / 'SUSPENDED.pt'
                    assert not suspended.exists(), 'No suspended state overwrite'
                    torch.save(e.snapshot(), suspended)
                    status = {'status': 'SUSPENDED_WALL_CAP', 'reason': 'Administrative wall cap, not model failure',
                              'arm': args.arm, 'step': e.step, 'counts': dict(e.counts),
                              'completed_points': [x['step'] for x in points],
                              'snapshot': bound_file(suspended), 'freeze_sha256': freeze_hash,
                              'events_sha256': sha(out / 'EVENTS.jsonl'), 'wall_seconds': wall_seconds,
                              'elapsed_training_wall_seconds': time.monotonic() - train_start,
                              'scientific_completion': False, 'eligible_for_scoring': False,
                              'automatic_restart_allowed': False}
                    write(out / 'STATE.json', status)
                    write(out / 'SUSPENDED.json', status)
                    return True
                while e.step < freeze['checkpoints'][-1]:
                    if suspend_if_wall_cap():
                        return
                    event = e.update()
                    log.write(json.dumps(event, ensure_ascii=False) + '\n')
                    if suspend_if_wall_cap():
                        return
                    if e.step in freeze['checkpoints']:
                        log.flush()
                        points.append(save_point(e, f, q, out))
                        write(out / 'STATE.json', {'status': 'running', 'arm': args.arm, 'step': e.step,
                              'last_event': event, 'completed_points': [x['step'] for x in points],
                              'counts': dict(e.counts), 'seconds': time.time() - start})
                if suspend_if_wall_cap():
                    return
            torch.cuda.synchronize()
            report = {'status': 'COMPLETED', 'arm': args.arm, 'science_updates': e.step,
                      'freeze_sha256': freeze_hash, 'evaluations': points, 'counts': dict(e.counts),
                      'events_sha256': sha(out / 'EVENTS.jsonl'), 'seconds': time.time() - start,
                      'wall_seconds': wall_seconds, 'elapsed_training_wall_seconds': time.monotonic() - train_start,
                      'max_allocated_GPU_bytes': torch.cuda.max_memory_allocated(), 'query_truth_present': False}
            write(out / 'COMPLETED.json', report)
            write(out / 'STATE.json', {'status': 'completed_pending_saved_audit', 'step': e.step,
                                      'completed_points': [x['step'] for x in points], 'counts': dict(e.counts)})
        else:
            report = read(out / 'COMPLETED.json')
            assert report['status'] == 'COMPLETED' and report['freeze_sha256'] == freeze_hash
            assert report['science_updates'] == freeze['checkpoints'][-1]
            assert [x['step'] for x in report['evaluations']] == freeze['checkpoints']
            e = make_engine(f, freeze, freeze['checkpoints'][-1])
            checks = []
            for point in report['evaluations']:
                for key in ('checkpoint', 'fit_eval', 'query_prediction'):
                    path = (ROOT / point[key]['path']).resolve()
                    assert path.is_relative_to(ROOT.resolve()) and sha(path) == point[key]['sha256']
                state = torch.load(ROOT / point['checkpoint']['path'], map_location='cpu', weights_only=False)
                e.restore(state, point['step'])
                before = digest(e.computational_state())
                assert before == point['computational_state_digest']
                savedfit = torch.load(ROOT / point['fit_eval']['path'], map_location='cpu', weights_only=False)
                savedquery = torch.load(ROOT / point['query_prediction']['path'], map_location='cpu', weights_only=False)
                assert set(savedfit) == set(savedquery) == {'ids', 'pred'}
                assert savedfit['ids'] == f['ids'] and savedquery['ids'] == q['ids']
                fp = e.predict(f['raw22']); qp = e.predict(q['raw22'])
                assert torch.equal(fp, savedfit['pred']) and torch.equal(qp, savedquery['pred'])
                assert fit_metrics(f['targets'], fp) == point['FIT']
                assert point['nonpositive_counts'] == {'FIT': (fp <= 0).sum(0).tolist(), 'query': (qp <= 0).sum(0).tolist()}
                assert point['candidate_valid_positive'] == bool((fp > 0).all() and (qp > 0).all())
                assert digest(e.computational_state()) == before and dict(e.counts) == point['counts']
                checks.append({'name': point['name'], 'step': point['step'],
                    'checkpoint_sha256': point['checkpoint']['sha256'],
                    'fit_eval_sha256': point['fit_eval']['sha256'],
                    'query_prediction_sha256': point['query_prediction']['sha256'],
                    'saved_decode_exact': True, 'all_state_unchanged': True,
                    'all_model_optimizer_RNG_restore_exact': True, 'FIT_metrics_exact': True})
            assert sha(out / 'EVENTS.jsonl') == report['events_sha256']
            events = [json.loads(x) for x in (out / 'EVENTS.jsonl').read_text(encoding='utf-8').splitlines()]
            assert [x['step'] for x in events] == list(range(1, freeze['checkpoints'][-1] + 1))
            write(out / 'AUDIT_COMPLETED.json', {'pass': True, 'freeze_sha256': freeze_hash,
                'rows': checks, 'query_truth_present': False, 'events_hash_exact': True,
                'completed_report_sha256': sha(out / 'COMPLETED.json'), 'seconds': time.time() - start,
                'scientific_retraining_updates': 0,
                'scope': 'All saved GPU decoders/FIT_EVAL, full model optimizer RNG state; not full trajectory replay.'})
    except Exception as exc:
        write(out / (args.mode + '_FAILED.json'), {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
