"""Finite NAS actions. Search/extraction load FIT only, never query features/truth.

Each invocation is a separately recorded action; no action automatically launches
scientific training, graph extraction, hard retraining or continuation.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '2'
from pathlib import Path
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
import time
import traceback
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parent.parent
STOP_NEW_UPDATES_UTC = datetime(2026, 10, 4, 3, 0, 0, tzinfo=timezone.utc)
STOP_NEW_PHASES_UTC = datetime(2026, 10, 4, 2, 0, 0, tzinfo=timezone.utc)
torch.set_num_threads(2)
torch.set_num_interop_threads(2)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def rooted(path):
    p = Path(path)
    if not p.is_absolute(): p = ROOT / p
    p = p.resolve()
    assert p.is_relative_to(ROOT.resolve()), 'File outside independent NAS root'
    return p


def bound(path):
    p = rooted(path)
    return {'path': p.relative_to(ROOT).as_posix(), 'sha256': sha(p)}


def verified(ref):
    assert set(ref) == {'path', 'sha256'}
    p = rooted(ref['path'])
    assert sha(p) == ref['sha256'], ('Artifact SHA mismatch', ref['path'])
    return p


class AdministrativeStop(RuntimeError): pass


def deadline_guard():
    if datetime.now(timezone.utc) >= STOP_NEW_UPDATES_UTC:
        raise AdministrativeStop('UTC 2026-10-04T03:00:00Z stop-new-updates boundary reached')


def identity():
    p = psutil.Process()
    return {'pid': p.pid, 'created': p.create_time(), 'exe': p.exe(), 'cmdline': p.cmdline(),
            'recorded_utc': datetime.now(timezone.utc).isoformat()}


def check_sources(freeze):
    assert freeze['source_sha256'] and freeze['packet_sha256']
    assert 'nas_worker.py' in freeze['source_sha256'] and sha(__file__) == freeze['source_sha256']['nas_worker.py']
    for name, expected in freeze['source_sha256'].items():
        assert Path(name).name == name and sha(ROOT / 'source' / name) == expected, ('source', name)
    for name, expected in freeze['packet_sha256'].items():
        assert Path(name).name == name and sha(ROOT / 'packets' / name) == expected, ('packet', name)


def load_packets(freeze, hard):
    allowed = {'FIT.pt', 'QUERY_FEATURES.pt'} if hard else {'FIT.pt'}
    assert set(freeze['packet_sha256']) == allowed, 'Search never admits query features or labels'
    # No recursive data loader: only these explicitly hashed, stage-allowed files.
    f = torch.load(ROOT / 'packets' / 'FIT.pt', map_location='cpu', weights_only=False)
    required = {'schema', 'scope', 'ids', 'raw22', 'targets', 'feature_names'}
    allowed_fit = required | {'category', 'fit_units', 'transforms', 'target_log_mean', 'target_log_std', 'target_names'}
    assert required <= set(f) <= allowed_fit, 'Strict FIT packet schema'
    assert f['schema'] == 'raw22_FIT_v1'
    assert f['scope'] == freeze['scope'] == 'repeat_f0_inner'
    assert len(f['ids']) == len(set(f['ids'])) == 1468
    assert f['raw22'].shape == (1468, 22) and f['targets'].shape == (1468, 2)
    assert bool(torch.isfinite(f['raw22']).all() and torch.isfinite(f['targets']).all() and (f['targets'] > 0).all())
    assert bool(((f['raw22'][:, 21] == 0) | (f['raw22'][:, 21] == 1)).all())
    assert len(f['feature_names']) in (21, 22)
    q = None
    if hard:
        q = torch.load(ROOT / 'packets' / 'QUERY_FEATURES.pt', map_location='cpu', weights_only=False)
        assert set(q) == {'schema', 'scope', 'ids', 'raw22', 'category', 'feature_names'}
        assert q['schema'] == 'raw22_query_features_v1'
        assert q['scope'] == f['scope'] and len(q['ids']) == len(set(q['ids'])) == 368
        assert not set(q['ids']) & set(f['ids']) and q['feature_names'] == f['feature_names']
        assert q['raw22'].shape == (368, 22) and bool(torch.isfinite(q['raw22']).all())
    return f, q


def validate_points(freeze):
    points = freeze['checkpoints']
    assert isinstance(points, list) and points and points == sorted(set(points))
    assert all(type(x) is int and x >= 0 for x in points) and points[0] == 0 and points[-1] > 0
    return points


def admission_check(path, manifest_hash, decision_hash=None):
    a = read(path)
    assert a['pass'] is True and a['freeze_sha256'] == manifest_hash, 'Independent admission required'
    if decision_hash is not None: assert a['decision_sha256'] == decision_hash
    return a


def metrics(y, pred, units=None):
    error = (pred.double() - y.double()).abs()
    wmape = error.sum(0) / y.double().abs().sum(0)
    out = {'wmape_iron': float(wmape[0]), 'wmape_time': float(wmape[1]),
           'mae_iron': float(error[:, 0].mean()), 'mae_time': float(error[:, 1].mean()),
           'local_score': float(100. - 50. * wmape.sum())}
    if units is not None: out['physical_MAE_training_units'] = float((error / units.double()).mean())
    return out


def make_engine(f, freeze, manifest_hash, arm, device, cap, hard):
    from nas_engine import Engine, HardEngine
    config = copy.deepcopy(freeze['config'])
    config['arm'] = arm
    binding = {'freeze_sha256': manifest_hash, 'scope': freeze['scope'], 'packets': freeze['packet_sha256'], 'arm': arm}
    if hard:
        graph = read(verified(freeze['graph']))
        binding['graph_sha256'] = freeze['graph']['sha256']
        return HardEngine(f, graph, config, binding, device=device, max_updates=cap)
    return Engine(f, config, binding, device=device, max_updates=cap)


def safe_pred(e, raw):
    pred = e.predict(raw)
    assert isinstance(pred, torch.Tensor) and pred.shape == (len(raw), 2)
    assert bool(torch.isfinite(pred).all())
    return pred.detach().cpu().clone()


def save_point(e, f, q, out, arm, hard):
    from state_tools import digest
    checkpoint = out / f'step{e.step:05d}.pt'
    assert not checkpoint.exists(), 'No saved checkpoint overwrite'
    torch.save(e.snapshot(), checkpoint)
    before = digest(e.computational_state())
    receipt = {'name': f'{arm}_step{e.step:05d}', 'arm': arm, 'step': e.step,
               'checkpoint': bound(checkpoint), 'counts': dict(e.counts),
               'computational_state_digest': before}
    if not hard:
        for role, packet in (('A', e.A), ('B', e.B)):
            pred = safe_pred(e, packet['raw22'])
            path = out / f'{role}{e.step:05d}.pt'
            assert not path.exists()
            torch.save({'ids': list(packet['ids']), 'pred': pred}, path)
            receipt[role + '_prediction'] = bound(path)
            units = torch.as_tensor(e.A['targets']).float().abs().mean(0)
            receipt[role] = metrics(torch.as_tensor(packet['targets']).cpu(), pred, units.cpu())
        receipt['split'] = {k: v for k, v in e.split.items() if k not in ('A_indices', 'B_indices', 'A_ids', 'B_ids')}
        receipt['split'].update(A_rows=len(e.A['ids']), B_rows=len(e.B['ids']))
    else:
        for role, packet in (('fit_eval', f), ('query_prediction', q)):
            pred = safe_pred(e, packet['raw22'])
            path = out / f'{role}{e.step:05d}.pt'
            assert not path.exists()
            torch.save({'ids': list(packet['ids']), 'pred': pred}, path)
            receipt[role] = bound(path)
            receipt[role + '_nonpositive'] = (pred <= 0).sum(0).tolist()
            if role == 'fit_eval': receipt['FIT'] = metrics(torch.as_tensor(f['targets']).cpu(), pred)
    receipt['diagnostics'] = e.model.diagnostics(e.xA if not hard else e.x)
    assert digest(e.computational_state()) == before, 'Saved decoding must preserve all computational state'
    receipt['saved_prediction_state_unchanged'] = True
    return receipt


def audit_point(e, f, q, point, hard):
    from state_tools import digest
    state = torch.load(verified(point['checkpoint']), map_location='cpu', weights_only=False)
    e.restore(state, point['step'])
    before = digest(e.computational_state())
    assert before == point['computational_state_digest'] and e.counts == point['counts']
    roles = [('fit_eval', f), ('query_prediction', q)] if hard else [('A', e.A), ('B', e.B)]
    for role, packet in roles:
        key = role if hard else role + '_prediction'
        saved = torch.load(verified(point[key]), map_location='cpu', weights_only=False)
        assert set(saved) == {'ids', 'pred'} and saved['ids'] == list(packet['ids'])
        pred = safe_pred(e, packet['raw22'])
        assert torch.equal(pred, saved['pred']), 'Independent saved decoder exact'
        if not hard:
            units = torch.as_tensor(e.A['targets']).float().abs().mean(0)
            assert metrics(torch.as_tensor(packet['targets']).cpu(), pred, units.cpu()) == point[role]
        elif role == 'fit_eval': assert metrics(torch.as_tensor(f['targets']).cpu(), pred) == point['FIT']
        if hard: assert point[role + '_nonpositive'] == (pred <= 0).sum(0).tolist()
    assert e.model.diagnostics(e.xA if not hard else e.x) == point['diagnostics']
    assert digest(e.computational_state()) == before
    return {'name': point['name'], 'step': point['step'], 'checkpoint_sha256': point['checkpoint']['sha256'],
            'saved_decode_exact': True, 'all_model_optimizer_RNG_restore_exact': True,
            'all_state_unchanged': True, 'metrics_exact': True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['stage', 'gate', 'gate_resume', 'train', 'audit', 'extract', 'hardtrain'])
    ap.add_argument('--manifest', default='FREEZE.json')
    ap.add_argument('--arm', required=True)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--admission', default='ADMISSION.json')
    ap.add_argument('--decision')
    args = ap.parse_args()
    assert args.arm.replace('_', '').isalnum(), 'Safe finite arm identifier'
    # Identity is recorded before source validation, packet loading or model work.
    if args.mode.startswith('gate'): out = ROOT / 'engineering' / args.device / args.arm
    elif args.mode == 'extract': out = ROOT / 'extraction' / args.arm
    elif args.mode == 'stage': out = ROOT / 'staging' / args.arm
    else: out = ROOT / 'runs' / args.arm
    out.mkdir(parents=True, exist_ok=True)
    driver = out / (args.mode + '_DRIVER.json')
    with driver.open('x', encoding='utf-8') as stream:
        json.dump(identity(), stream, ensure_ascii=False, indent=2)
    started = time.time()
    e = None
    try:
        deadline_guard()
        manifest_path = rooted(args.manifest)
        freeze = read(manifest_path)
        manifest_hash = sha(manifest_path)
        check_sources(freeze)
        hard = freeze.get('kind', 'search') == 'hard'
        assert freeze.get('kind', 'search') in ('search', 'hard')
        arms = freeze.get('arms', ['L', 'U'] if not hard else [freeze.get('run_id')])
        assert args.arm in arms, 'Arm must be explicitly frozen'
        assert datetime.fromisoformat(freeze['deadline_utc']).astimezone(timezone.utc) == STOP_NEW_UPDATES_UTC, 'Frozen update deadline'
        if hard: assert freeze['run_id'] == args.arm, 'Independent hard run identifier'
        assert (args.mode != 'train' or not hard) and (args.mode != 'hardtrain' or hard)
        assert args.mode != 'extract' or not hard
        f, q = load_packets(freeze, hard)
        points = validate_points(freeze)
        from state_tools import digest
        if args.mode == 'stage':
            write(out / 'STAGED.json', {'pass': True, 'freeze_sha256': manifest_hash,
                  'kind': freeze.get('kind', 'search'), 'FIT_rows': len(f['ids']),
                  'query_features_read': hard, 'query_truth_present': False,
                  'scientific_updates': 0, 'deadline_utc': STOP_NEW_UPDATES_UTC.isoformat()})
            return
        cap = 3 if args.mode.startswith('gate') else points[-1]
        e = make_engine(f, freeze, manifest_hash, args.arm, args.device, cap, hard)
        if args.mode in ('gate', 'gate_resume'):
            if args.mode == 'gate_resume':
                e.restore(torch.load(out / 'step2.pt', map_location='cpu', weights_only=False), 2)
                deadline_guard(); event = e.update()
                write(out / 'RESUMED.json', {'state': digest(e.computational_state()), 'event': event})
                return
            initial = save_point(e, f, q, out, args.arm, hard)
            events = []
            for _ in range(2): deadline_guard(); events.append(e.update())
            torch.save(e.snapshot(), out / 'step2.pt')
            deadline_guard(); events.append(e.update())
            expected = {'state': digest(e.computational_state()), 'event': events[-1]}
            command = [sys.executable, '-X', 'utf8', '-B', str(Path(__file__).resolve()), 'gate_resume',
                       '--manifest', str(manifest_path), '--arm', args.arm, '--device', args.device]
            result = subprocess.run(command, capture_output=True, text=True, timeout=300)
            (out / 'resume.stdout.log').write_text(result.stdout, encoding='utf-8')
            (out / 'resume.stderr.log').write_text(result.stderr, encoding='utf-8')
            assert result.returncode == 0, result.stderr
            assert read(out / 'RESUMED.json') == expected, 'Fresh-process complete 2-to-3 state/event exact'
            raw = f['raw22'] if hard else e.B['raw22']
            normal = safe_pred(e, raw); chunk = e.predict(raw, batch_size=37)
            assert torch.allclose(normal, chunk, rtol=1e-7, atol=1e-5)
            write(out / 'GATE.json', {'pass': True, 'arm': args.arm, 'device': args.device,
                  'freeze_sha256': manifest_hash, 'initial_point': initial, 'events': events,
                  'runtime': e.runtime, 'freshprocess_restore_exact': True,
                  'batch_partition_max_abs': float((normal - chunk).abs().max()),
                  'engineering_updates': 4, 'scientific_updates': 0,
                  'query_features_read': hard, 'query_truth_present': False,
                  'seconds': time.time() - started})
            return
        if args.mode in ('train', 'hardtrain'):
            if datetime.now(timezone.utc) >= STOP_NEW_PHASES_UTC:
                raise AdministrativeStop('No new scientific phase after UTC 2026-10-04T02:00:00Z')
            admission_check(rooted(args.admission), manifest_hash)
            assert args.device == 'cuda', 'Scientific execution explicitly GPU'
            for device in ('cpu', 'cuda'):
                gate = read(ROOT / 'engineering' / device / args.arm / 'GATE.json')
                assert gate['pass'] is True and gate['freeze_sha256'] == manifest_hash
            wall = float(freeze.get('wall_seconds', freeze['config'].get('wall_seconds', 0)))
            assert 0 < wall < float('inf'), 'Frozen finite wall cap required'
            train_start = time.monotonic()
            saved = [save_point(e, f, q, out, args.arm, hard)]
            with (out / 'EVENTS.jsonl').open('x', encoding='utf-8') as log:
                while e.step < points[-1]:
                    deadline_guard()
                    if time.monotonic() - train_start >= wall: raise AdministrativeStop('Frozen wall cap')
                    event = e.update()
                    log.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n'); log.flush()
                    deadline_guard()
                    if e.step in points:
                        saved.append(save_point(e, f, q, out, args.arm, hard))
                        write(out / 'STATE.json', {'status': 'running', 'arm': args.arm, 'step': e.step,
                              'counts': dict(e.counts), 'completed_points': [p['step'] for p in saved],
                              'last_event': event, 'freeze_sha256': manifest_hash})
                if time.monotonic() - train_start >= wall: raise AdministrativeStop('Frozen wall cap')
            torch.cuda.synchronize()
            report = {'status': 'COMPLETED', 'arm': args.arm, 'kind': 'hard' if hard else 'search',
                      'science_updates': e.step, 'counts': dict(e.counts), 'evaluations': saved,
                      'freeze_sha256': manifest_hash, 'events_sha256': sha(out / 'EVENTS.jsonl'),
                      'seconds': time.time() - started, 'wall_seconds': wall,
                      'query_features_read': hard, 'query_truth_present': False,
                      'max_allocated_GPU_bytes': torch.cuda.max_memory_allocated()}
            write(out / 'COMPLETED.json', report)
            write(out / 'STATE.json', {'status': 'completed_pending_saved_audit', 'step': e.step,
                                      'counts': dict(e.counts), 'freeze_sha256': manifest_hash})
        elif args.mode == 'audit':
            report = read(out / 'COMPLETED.json')
            assert report['status'] == 'COMPLETED' and report['freeze_sha256'] == manifest_hash
            assert report['science_updates'] == points[-1]
            assert [p['step'] for p in report['evaluations']] == points
            checks = [audit_point(e, f, q, p, hard) for p in report['evaluations']]
            assert sha(out / 'EVENTS.jsonl') == report['events_sha256']
            events = [json.loads(v) for v in (out / 'EVENTS.jsonl').read_text(encoding='utf-8').splitlines()]
            assert [v['step'] for v in events] == list(range(1, points[-1] + 1))
            write(out / 'AUDIT_COMPLETED.json', {'pass': True, 'freeze_sha256': manifest_hash, 'rows': checks,
                  'events_hash_exact': True, 'completed_report_sha256': sha(out / 'COMPLETED.json'),
                  'query_features_read': hard, 'query_truth_present': False,
                  'scientific_retraining_updates': 0, 'seconds': time.time() - started,
                  'scope': 'All saved CUDA model/optimizers/all RNG/state/AB or FIT decoders and metrics; not trajectory retraining.'})
        else:
            assert args.decision, 'Extraction needs a separate actor decision'
            decision_path = rooted(args.decision)
            decision = read(decision_path)
            admission_check(rooted(args.admission), manifest_hash, sha(decision_path))
            assert decision['arm'] == args.arm and decision['action'] == 'EXTRACT_HARD_GRAPH'
            step = decision['step']
            assert type(step) is int and step in points and step > 0
            audit = read(verified(decision['audit_report']))
            assert audit['pass'] is True and audit['freeze_sha256'] == manifest_hash
            assert any(r['step'] == step and r['checkpoint_sha256'] == decision['checkpoint']['sha256']
                       and r['saved_decode_exact'] is True and r['all_model_optimizer_RNG_restore_exact'] is True
                       for r in audit['rows']), 'Selected endpoint must be actually independently audited'
            e.restore(torch.load(verified(decision['checkpoint']), map_location='cpu', weights_only=False), step)
            before = digest(e.computational_state())
            from nas_model import extract_hard_graph
            graph = extract_hard_graph(e.model, e.xB, e.yB, quota=(1, 3))
            assert digest(e.computational_state()) == before, 'Extraction has no update or RNG mutation'
            assert graph['quota'] == [1, 3] and len(graph['edges']) == 4
            assert len(graph['removal_delta']) == 2 and all(len(row) == 210 for row in graph['removal_delta'])
            graphpath = out / 'GRAPH.json'
            assert not graphpath.exists(), 'No graph overwrite'
            write(graphpath, graph)
            write(out / 'EXTRACTION_COMPLETED.json', {'pass': True, 'graph': bound(graphpath),
                  'freeze_sha256': manifest_hash, 'decision': bound(decision_path),
                  'source_checkpoint': decision['checkpoint'], 'source_audit': decision['audit_report'],
                  'actual_endpoint_step': step, 'all_state_unchanged': True,
                  'query_features_read': False, 'query_truth_present': False,
                  'scientific_updates': 0, 'hard_training_admitted': False,
                  'seconds': time.time() - started})
    except AdministrativeStop as exc:
        state = {'status': 'SUSPENDED_ADMINISTRATIVE', 'reason': str(exc), 'mode': args.mode,
                 'scientific_completion': False, 'automatic_restart_allowed': False,
                 'deadline_utc': STOP_NEW_UPDATES_UTC.isoformat()}
        if e is not None:
            path = out / (args.mode + '_SUSPENDED.pt')
            assert not path.exists()
            torch.save(e.snapshot(), path)
            state.update(step=e.step, counts=dict(e.counts), snapshot=bound(path))
        write(out / (args.mode + '_SUSPENDED.json'), state)
        write(out / 'STATE.json', state)
    except Exception as exc:
        write(out / (args.mode + '_FAILED.json'), {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__': main()
