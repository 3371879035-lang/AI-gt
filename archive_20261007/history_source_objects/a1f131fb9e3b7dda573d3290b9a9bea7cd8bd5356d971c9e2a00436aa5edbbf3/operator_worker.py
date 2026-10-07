"""FIT-only operator search worker with complete evidence manifests.

The worker has no query/test argument or deserialization path. Search and hard
training are separate modes. Every saved checkpoint carries canonical relative
paths, byte hashes and full FIT metrics; audit mode restores those states in a
fresh process and recomputes the metrics without updates.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, traceback
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent

def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding='utf-8')

def sha_bytes(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def sha_obj(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def identity():
    import psutil
    p = psutil.Process()
    return {'pid': p.pid, 'created': p.create_time(), 'exe': p.exe(),
            'cmdline': p.cmdline(), 'recorded_utc': time.time()}

def python_hashes(directory):
    directory = Path(directory).resolve()
    return {p.name: sha_bytes(p) for p in sorted(directory.glob('*.py'))}

def fixed_config():
    return {'seed': 742, 'batch_A': 128, 'batch_B': 128,
            'lr_W': .001, 'lr_alpha': .0003, 'warmup_W_only': 50,
            'max_updates': 500, 'points': [0, 50, 200, 500]}

def relative_checkpoint(out, checkpoint):
    out = Path(out).resolve(); checkpoint = Path(checkpoint).resolve()
    try:
        rel = checkpoint.relative_to(out)
    except ValueError as exc:
        raise ValueError('checkpoint outside output root') from exc
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError('unsafe checkpoint relative path')
    return rel.as_posix()

def load_fit(path):
    path = Path(path).resolve()
    return path, torch.load(path, map_location='cpu', weights_only=False)

def make_binding(fit_path, fit, source_hashes, runtime_hashes, config,
                 training_started, extra=None):
    binding = {'scope': str(fit.get('scope', 'unknown')),
               'fit_sha256': sha_bytes(fit_path),
               'source_sha256': dict(source_hashes),
               'runtime_sha256': dict(runtime_hashes),
               'config_sha256': sha_obj(config),
               'training_started': bool(training_started)}
    if extra: binding.update(extra)
    binding['binding_sha256'] = sha_obj({k: v for k, v in binding.items()
                                         if k != 'binding_sha256'})
    return binding

def binding_sha(binding):
    return sha_obj({k: v for k, v in binding.items() if k != 'binding_sha256'})

def import_runtime(source):
    source = Path(source).resolve()
    sys.path.insert(0, str(source)); sys.path.insert(0, str(ROOT))
    from operator_engine import HardOperatorEngine, OperatorSearchEngine, validate_fit
    return HardOperatorEngine, OperatorSearchEngine, validate_fit

def assert_common_manifest(comp, fit_path, source_hashes, runtime_hashes, config):
    if comp.get('status') != 'COMPLETED': raise ValueError('training manifest is not COMPLETED')
    if comp.get('fit_sha256') != sha_bytes(fit_path): raise ValueError('FIT hash mismatch')
    if comp.get('source_sha256') != source_hashes: raise ValueError('source hash mismatch')
    if comp.get('runtime_sha256') != runtime_hashes: raise ValueError('runtime hash mismatch')
    if comp.get('config') != config or comp.get('config_sha256') != sha_obj(config): raise ValueError('config mismatch')
    binding = comp.get('binding')
    if not isinstance(binding, dict) or binding.get('binding_sha256') != binding_sha(binding): raise ValueError('binding hash mismatch')
    if binding.get('fit_sha256') != comp['fit_sha256']: raise ValueError('binding FIT mismatch')
    if binding.get('source_sha256') != source_hashes or binding.get('runtime_sha256') != runtime_hashes: raise ValueError('binding source/runtime mismatch')
    if binding.get('config_sha256') != sha_obj(config): raise ValueError('binding config mismatch')
    if comp.get('query_features_read') is not False or comp.get('query_truth_present') is not False: raise ValueError('query/test contamination flag')
    return binding

def search_checkpoint(e, out, step):
    from state_tools import digest
    snap = e.snapshot(); metrics = e.evaluate()
    if metrics['state_sha256'] != digest(snap['state']): raise AssertionError('evaluation state hash differs from checkpoint')
    cp = Path(out).resolve() / f'step{step:05d}.pt'; torch.save(snap, cp)
    return {'step': int(step), 'checkpoint_relpath': relative_checkpoint(out, cp),
            'checkpoint_sha256': sha_bytes(cp), 'state_sha256': snap['sha256'], 'metrics': metrics}

def hard_checkpoint(e, out, step):
    from state_tools import digest
    snap = e.snapshot(); metrics = e.evaluate()
    if digest(snap['state']) != digest(e.state()): raise AssertionError('hard evaluation changed state')
    cp = Path(out).resolve() / f'step{step:05d}.pt'; torch.save(snap, cp)
    return {'step': int(step), 'checkpoint_relpath': relative_checkpoint(out, cp),
            'checkpoint_sha256': sha_bytes(cp), 'state_sha256': snap['sha256'], 'metrics': metrics}

def run(a, out):
    source = Path(a.source_dir).resolve(); source_hashes = python_hashes(source); runtime_hashes = python_hashes(ROOT)
    HardOperatorEngine, OperatorSearchEngine, validate_fit = import_runtime(source)
    if a.mode == 'stage':
        write(out / 'READY.json', {'schema': 'operator_runtime_ready_v2', 'pass': True,
            'source_dir': str(source), 'source_files': sorted(source_hashes), 'runtime_files': sorted(runtime_hashes),
            'source_sha256': source_hashes, 'runtime_sha256': runtime_hashes, 'training_started': False,
            'official_packet_read': False, 'query_features_read': False, 'query_truth_present': False}); return
    if a.mode == 'synthetic_gate':
        g = torch.Generator(device='cpu').manual_seed(742); x = torch.randn(64, 22, generator=g); x[:, 21] = torch.arange(64) % 2
        y = torch.exp(torch.stack((0.1 + .05*x[:, 0], .3 - .03*x[:, 1]), 1))
        fit = {'raw22': x, 'targets': y, 'ids': [f'syn-{i:04d}' for i in range(64)], 'feature_names': [f'f{i}' for i in range(22)], 'scope': 'synthetic_gate'}
        cfg = fixed_config(); binding = {'scope': 'synthetic_gate', 'training_started': False}
        e = OperatorSearchEngine(fit, cfg, binding, arm='L', device='cpu', max_updates=52)
        for _ in range(52): e.update()
        snap = e.snapshot(); torch.save(snap, out / 'snapshot.pt')
        check = OperatorSearchEngine(fit, cfg, binding, arm='L', device='cpu', max_updates=53); check.restore(torch.load(out / 'snapshot.pt', map_location='cpu', weights_only=False), 52)
        before = check.snapshot()['sha256']; ev = check.update()
        if ev['step'] != 53 or before == check.snapshot()['sha256']: raise AssertionError('synthetic restore did not advance')
        write(out / 'SNAPSHOT_SHA.json', {'sha256': snap['sha256'], 'step': 52})
        write(out / 'GATE.json', {'pass': True, 'schema': 'operator_runtime_synthetic_restore_v1', 'source_dir': str(source), 'steps': 53, 'fresh_restore_exact': True, 'official_packet_read': False, 'query_features_read': False, 'query_truth_present': False, 'training_started': False, 'snapshot_sha256': snap['sha256']}); return
    if not a.fit or not a.arm: raise ValueError('FIT path and arm required')
    fit_path, fit = load_fit(a.fit); validate_fit(fit); cfg = fixed_config()
    if a.mode == 'gate':
        binding = make_binding(fit_path, fit, source_hashes, runtime_hashes, cfg, False)
        e = OperatorSearchEngine(fit, cfg, binding, arm=a.arm, device=a.device, max_updates=3); initial = e.snapshot(); events = [e.update() for _ in range(3)]
        torch.save(initial, out / 'initial.pt'); write(out / 'GATE.json', {'pass': True, 'schema': 'operator_runtime_fit_gate_v2', 'arm': a.arm, 'device': a.device, 'fit_sha256': binding['fit_sha256'], 'source_sha256': source_hashes, 'runtime_sha256': runtime_hashes, 'config_sha256': sha_obj(cfg), 'updates': 3, 'event_count': len(events), 'query_features_read': False, 'query_truth_present': False}); return
    if a.mode == 'train':
        if a.device != 'cuda' or int(a.steps) != 500: raise ValueError('scientific train requires CUDA and cap500')
        binding = make_binding(fit_path, fit, source_hashes, runtime_hashes, cfg, True)
        e = OperatorSearchEngine(fit, cfg, binding, arm=a.arm, device=a.device, max_updates=500); events = []; saved = []
        saved.append(search_checkpoint(e, out, 0))
        while e.step < 500:
            events.append(e.update())
            if e.step in cfg['points'][1:]: saved.append(search_checkpoint(e, out, e.step))
        events_path = out / 'EVENTS.jsonl'; events_path.write_text('\n'.join(json.dumps(x, allow_nan=False) for x in events) + '\n', encoding='utf-8')
        write(out / 'COMPLETED.json', {'status': 'COMPLETED', 'schema': 'operator_runtime_fit_train_v2', 'arm': a.arm, 'steps': e.step, 'checkpoints': saved, 'events_sha256': sha_bytes(events_path), 'fit_sha256': binding['fit_sha256'], 'source_sha256': source_hashes, 'runtime_sha256': runtime_hashes, 'config': cfg, 'config_sha256': sha_obj(cfg), 'binding': binding, 'query_features_read': False, 'query_truth_present': False}); return
    if a.mode == 'audit':
        comp = json.loads((out / 'COMPLETED.json').read_text(encoding='utf-8'))
        audit_cfg = comp.get('config', cfg)
        base_cfg = fixed_config()
        for key, value in base_cfg.items():
            if audit_cfg.get(key) != value:
                raise ValueError('audit config does not obey frozen protocol')
        binding = assert_common_manifest(comp, fit_path, source_hashes, runtime_hashes, audit_cfg); from state_tools import digest
        events_path = out / 'EVENTS.jsonl'
        if comp.get('schema') == 'operator_runtime_fit_train_v2' and sha_bytes(events_path) != comp.get('events_sha256'): raise ValueError('EVENTS hash mismatch')
        rows = []
        if comp.get('schema') == 'operator_runtime_fit_train_v2':
            for item in comp['checkpoints']:
                cp = (out / item['checkpoint_relpath']).resolve()
                if relative_checkpoint(out, cp) != item['checkpoint_relpath'] or sha_bytes(cp) != item['checkpoint_sha256']: raise ValueError('search checkpoint path/hash mismatch')
                snap = torch.load(cp, map_location='cpu', weights_only=False); e = OperatorSearchEngine(fit, comp['config'], binding, arm=comp['arm'], device=a.device, max_updates=comp['steps']); e.restore(snap, int(item['step'])); metrics = e.evaluate()
                if metrics != item['metrics'] or digest(snap['state']) != metrics['state_sha256']: raise ValueError('search metric/state mismatch')
                rows.append({'step': item['step'], 'checkpoint_relpath': item['checkpoint_relpath'], 'checkpoint_sha256': item['checkpoint_sha256'], 'state_sha256': snap['sha256'], 'restore_exact': True, 'metrics_exact': True, 'state_preserved': True})
            schema = 'operator_runtime_fit_audit_v2'
        elif comp.get('schema') == 'operator_runtime_hard_train_v2':
            genotype = comp['genotype']
            for item in comp['checkpoints']:
                cp = (out / item['checkpoint_relpath']).resolve()
                if relative_checkpoint(out, cp) != item['checkpoint_relpath'] or sha_bytes(cp) != item['checkpoint_sha256']: raise ValueError('hard checkpoint path/hash mismatch')
                snap = torch.load(cp, map_location='cpu', weights_only=False); e = HardOperatorEngine(fit, genotype, audit_cfg, binding, device=a.device, max_updates=comp['steps']); e.restore(snap, int(item['step'])); metrics = e.evaluate()
                if metrics != item['metrics'] or digest(snap['state']) != digest(e.state()): raise ValueError('hard metric/state mismatch')
                rows.append({'step': item['step'], 'checkpoint_relpath': item['checkpoint_relpath'], 'checkpoint_sha256': item['checkpoint_sha256'], 'state_sha256': snap['sha256'], 'restore_exact': True, 'metrics_exact': True, 'state_preserved': True})
            schema = 'operator_runtime_hard_audit_v2'
        else: raise ValueError('unsupported COMPLETED schema')
        write(out / 'AUDIT_COMPLETED.json', {'pass': True, 'schema': schema, 'rows': rows, 'fit_sha256': comp['fit_sha256'], 'source_sha256': source_hashes, 'runtime_sha256': runtime_hashes, 'config_sha256': sha_obj(audit_cfg), 'binding_sha256': binding['binding_sha256'], 'query_features_read': False, 'query_truth_present': False, 'scientific_retraining_updates': 0}); return
    if a.mode == 'extract':
        if not a.checkpoint: raise ValueError('extract requires checkpoint')
        cp = Path(a.checkpoint).resolve(); train_out = cp.parent; comp_path = train_out / 'COMPLETED.json'; audit_path = train_out / 'AUDIT_COMPLETED.json'
        if not cp.is_file() or not comp_path.is_file() or not audit_path.is_file(): raise ValueError('extract requires checkpoint, COMPLETED and AUDIT_COMPLETED')
        comp = json.loads(comp_path.read_text(encoding='utf-8')); audit = json.loads(audit_path.read_text(encoding='utf-8'))
        if comp.get('schema') != 'operator_runtime_fit_train_v2' or audit.get('pass') is not True: raise ValueError('extract requires audited search train')
        if (audit.get('fit_sha256') != comp.get('fit_sha256') or
                audit.get('source_sha256') != comp.get('source_sha256') or
                audit.get('runtime_sha256') != comp.get('runtime_sha256')):
            raise ValueError('audit binding does not match search train')
        binding = assert_common_manifest(comp, fit_path, source_hashes, runtime_hashes, cfg); rel = relative_checkpoint(train_out, cp); matches = [x for x in comp['checkpoints'] if x.get('checkpoint_relpath') == rel]
        if len(matches) != 1 or sha_bytes(cp) != matches[0]['checkpoint_sha256']: raise ValueError('extract checkpoint manifest/hash mismatch')
        if not any(row.get('checkpoint_relpath') == rel and row.get('checkpoint_sha256') == matches[0]['checkpoint_sha256']
                   for row in audit.get('rows', [])):
            raise ValueError('audit has no matching checkpoint row')
        snap = torch.load(cp, map_location='cpu', weights_only=False)
        if a.device != snap['runtime']['device_type']: raise ValueError('extract device must match checkpoint runtime')
        e = OperatorSearchEngine(fit, comp['config'], binding, arm=comp['arm'], device=a.device, max_updates=comp['steps']); e.restore(snap, int(matches[0]['step']))
        from mixed_operator import extract_genotype
        from state_tools import digest
        before = digest(e.state()); graph = extract_genotype(e.model); after = digest(e.state())
        if before != after: raise ValueError('extraction changed state')
        graph_path = out / 'GRAPH.json'; write(graph_path, graph)
        write(out / 'EXTRACTION_COMPLETED.json', {'pass': True, 'schema': 'operator_runtime_extraction_v2', 'graph': graph_path.name, 'graph_sha256': sha_bytes(graph_path), 'actual_endpoint_step': int(matches[0]['step']), 'arm': comp['arm'], 'fit_sha256': comp['fit_sha256'], 'source_sha256': source_hashes, 'runtime_sha256': runtime_hashes, 'config_sha256': sha_obj(cfg), 'checkpoint_relpath': rel, 'checkpoint_sha256': matches[0]['checkpoint_sha256'], 'audit_sha256': sha_bytes(audit_path), 'all_state_unchanged': True, 'query_features_read': False, 'query_truth_present': False}); return
    if a.mode == 'hardtrain':
        if a.device != 'cuda' or int(a.steps) != 500 or not a.genotype: raise ValueError('hardtrain requires CUDA, cap500 and genotype')
        genotype_path = Path(a.genotype).resolve(); genotype = json.loads(genotype_path.read_text(encoding='utf-8')); cfg = dict(cfg); cfg['hard_genotype_sha256'] = sha_bytes(genotype_path); cfg['hard_genotype_obj_sha256'] = sha_obj(genotype)
        binding = make_binding(fit_path, fit, source_hashes, runtime_hashes, cfg, True, {'genotype_sha256': sha_bytes(genotype_path), 'genotype_obj_sha256': sha_obj(genotype)})
        e = HardOperatorEngine(fit, genotype, cfg, binding, device=a.device, max_updates=500); saved = []
        for step in cfg['points']:
            while e.step < step: e.update()
            saved.append(hard_checkpoint(e, out, step))
        write(out / 'COMPLETED.json', {'status': 'COMPLETED', 'schema': 'operator_runtime_hard_train_v2', 'steps': e.step, 'checkpoints': saved, 'genotype': genotype, 'genotype_sha256': sha_bytes(genotype_path), 'genotype_obj_sha256': sha_obj(genotype), 'fit_sha256': binding['fit_sha256'], 'source_sha256': source_hashes, 'runtime_sha256': runtime_hashes, 'config': cfg, 'config_sha256': sha_obj(cfg), 'binding': binding, 'query_features_read': False, 'query_truth_present': False}); return
    raise ValueError(f'unsupported mode {a.mode}')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', choices=['synthetic_gate','stage','gate','train','audit','extract','hardtrain'], required=True); ap.add_argument('--source-dir', required=True); ap.add_argument('--output', required=True); ap.add_argument('--fit'); ap.add_argument('--arm', choices=['L','U']); ap.add_argument('--device', choices=['cpu','cuda'], default='cpu'); ap.add_argument('--steps', type=int, default=500); ap.add_argument('--checkpoint'); ap.add_argument('--genotype'); a = ap.parse_args()
    out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=True); write(out / 'DRIVER.json', identity())
    try: run(a, out)
    except BaseException as exc:
        write(out / 'FAILED.json', {'status': 'FAILED', 'schema': 'operator_runtime_failed_v2', 'mode': a.mode, 'identity': identity(), 'error_type': type(exc).__name__, 'error': str(exc), 'traceback': traceback.format_exc(), 'query_features_read': False, 'query_truth_present': False}); raise

if __name__ == '__main__': main()
