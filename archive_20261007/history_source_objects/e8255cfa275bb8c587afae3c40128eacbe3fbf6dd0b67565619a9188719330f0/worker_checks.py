"""Synthetic packet/role/deadline checks; no real FIT or GPU/model execution."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import torch
import nas_worker as w


def rejected(call):
    try: call()
    except (AssertionError, w.AdministrativeStop): return
    raise AssertionError('Expected fail-closed rejection')


def main():
    source = Path(__file__).parent
    ast.parse((source / 'nas_worker.py').read_text(encoding='utf-8'))
    f = {'schema': 'raw22_FIT_v1', 'scope': 'repeat_f0_inner', 'ids': [f'synthetic_fit_{i}' for i in range(1468)],
         'raw22': torch.zeros(1468, 22), 'targets': torch.ones(1468, 2),
         'feature_names': [f'x{i}' for i in range(21)] + ['spout_no']}
    f['raw22'][:, 21] = torch.arange(1468) % 2
    q = {'schema': 'raw22_query_features_v1', 'scope': f['scope'], 'ids': [f'synthetic_query_{i}' for i in range(368)],
         'raw22': torch.zeros(368, 22), 'category': torch.zeros(368), 'feature_names': f['feature_names']}
    saved_load = w.torch.load
    calls = []
    def fake_load(path, **kwargs):
        calls.append(Path(path).name)
        return f if Path(path).name == 'FIT.pt' else q
    w.torch.load = fake_load
    try:
        freeze = {'scope': f['scope'], 'packet_sha256': {'FIT.pt': 'synthetic'}}
        fit, query = w.load_packets(freeze, False)
        assert fit is f and query is None and calls == ['FIT.pt']
        checks = ['search reads exactly FIT.pt, no query feature or target deserialize']
        calls.clear()
        rejected(lambda: w.load_packets(dict(freeze, packet_sha256={'FIT.pt': 'x', 'QUERY_FEATURES.pt': 'x'}), False))
        assert not calls
        checks.append('search rejects manifest containing query packet before deserialization')
        f['query_targets'] = torch.ones(368, 2)
        rejected(lambda: w.load_packets(freeze, False))
        del f['query_targets']
        checks.append('FIT payload rejects undeclared query-label field')
        hard = dict(freeze, packet_sha256={'FIT.pt': 'x', 'QUERY_FEATURES.pt': 'x'})
        w.load_packets(hard, True)
        q['targets'] = torch.ones(368, 2)
        rejected(lambda: w.load_packets(hard, True))
        del q['targets']
        checks.append('hard query packet feature-only exact keys; injected query truth rejected')
        q['ids'][0] = f['ids'][0]
        rejected(lambda: w.load_packets(hard, True))
        checks.append('FIT-query role overlap rejected')
    finally:
        w.torch.load = saved_load
    rejected(lambda: w.rooted(w.ROOT.parent / 'outside'))
    checks.append('artifact paths cannot escape own NAS root')
    old_datetime = w.datetime
    class AtDeadline:
        @staticmethod
        def now(tz): return datetime(2026, 10, 4, 3, 0, tzinfo=timezone.utc)
    w.datetime = AtDeadline
    try: rejected(w.deadline_guard)
    finally: w.datetime = old_datetime
    checks.append('UTC03:00 exact boundary rejects further work/update guard')
    out = {'pass': True, 'checks': checks, 'AST_pass': True, 'official_data_read': False,
           'model_updates': 0, 'GPU_launched': False,
           'nas_worker_sha256': hashlib.sha256((source / 'nas_worker.py').read_bytes()).hexdigest(),
           'api_review': {'Engine': 'fit,config,binding,device,max_updates; A/B packets and split; step/update/snapshot/restore/predict/runtime',
                          'HardEngine': 'fullfit,graph,config,binding,device,max_updates; x/y,predict/snapshot/restore/runtime',
                          'extract_hard_graph': 'model,xB,yB,quota; graph quota/edges/removal_delta/deletion_risk'},
           'actual_CPU_and_CUDA_gate_status': 'not launched here; worker mode gate requires independent freshprocess2to3 before scientific train',
           'audit_scope': 'Saved state and decoder audit, not full trajectory retraining',
           'limitations': ['Worker cannot prove an actor did not inspect forbidden labels elsewhere; worker inputs and code enforce its own role boundary.',
                           'First gate3 lies inside50step architecture warmup; engine/model dedicated synthetic tests cover architecture-step isolation and later-state restore.']}
    (source / 'WORKER_SOURCE_REVIEW.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
