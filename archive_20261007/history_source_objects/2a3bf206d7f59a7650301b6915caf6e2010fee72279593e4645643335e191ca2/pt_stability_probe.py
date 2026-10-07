"""Read-only FIT-B deletion-graph stability across audited saved GPU endpoints.

No optimizer update, continuation, query feature load or graph-training admission.
All endpoint graphs are diagnostics; this probe does not select a winner endpoint.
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
import nas_worker as worker
import torch
from nas_model import extract_hard_graph
from state_tools import digest


def target_graph(graph):
    return [[e['pair_id'] for e in graph['edges'] if e['target'] == target] for target in (0, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['L', 'U'], required=True)
    ap.add_argument('--admission', default='research_actor/PT_STABILITY_ADMISSION.json')
    args = ap.parse_args()
    out = ROOT / 'research_actor' / 'pt_stability' / args.arm
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'DRIVER.json').open('x', encoding='utf-8') as stream:
        json.dump(worker.identity(), stream, ensure_ascii=False, indent=2)
    started = time.time()
    try:
        worker.deadline_guard()
        freeze = worker.read(ROOT / 'FREEZE.json')
        freeze_sha = worker.sha(ROOT / 'FREEZE.json')
        admission_path = worker.rooted(args.admission)
        admission = worker.read(admission_path)
        assert admission['pass'] is True and admission['freeze_sha256'] == freeze_sha
        assert admission['probe_source_sha256'] == worker.sha(__file__)
        assert args.arm in admission['arms'] and set(admission['arms']) <= {'L', 'U'}
        steps = admission['checkpoints']
        assert steps and steps == sorted(set(steps)) and all(type(s) is int and s > 0 and s in freeze['checkpoints'] for s in steps)
        assert freeze['kind'] == 'search' and set(freeze['packet_sha256']) == {'FIT.pt'}
        worker.check_sources(freeze)
        f, q = worker.load_packets(freeze, False)
        assert q is None
        run = ROOT / 'runs' / args.arm
        report_path, audit_path = run / 'COMPLETED.json', run / 'AUDIT_COMPLETED.json'
        report, audit = worker.read(report_path), worker.read(audit_path)
        assert report['status'] == 'COMPLETED' and audit['pass'] is True
        assert report['freeze_sha256'] == audit['freeze_sha256'] == freeze_sha
        assert audit['completed_report_sha256'] == worker.sha(report_path)
        assert report['query_features_read'] is False and report['query_truth_present'] is False
        e = worker.make_engine(f, freeze, freeze_sha, args.arm, 'cuda', freeze['checkpoints'][-1], False)
        records = []
        for step in steps:
            worker.deadline_guard()
            points = [p for p in report['evaluations'] if p['step'] == step]
            assert len(points) == 1
            point = points[0]
            assert any(r['step'] == step and r['checkpoint_sha256'] == point['checkpoint']['sha256'] and
                       r['saved_decode_exact'] is True and r['all_model_optimizer_RNG_restore_exact'] is True for r in audit['rows'])
            snap = torch.load(worker.verified(point['checkpoint']), map_location='cpu', weights_only=False)
            e.restore(snap, step)
            before = digest(e.computational_state())
            assert before == point['computational_state_digest']
            saved_B = torch.load(worker.verified(point['B_prediction']), map_location='cpu', weights_only=False)
            assert set(saved_B) == {'ids', 'pred'} and saved_B['ids'] == list(e.B['ids'])
            decoded_B = e.predict(e.xB)
            assert torch.equal(decoded_B, saved_B['pred']), 'Saved GPU B decode exact before deletion probe'
            with torch.inference_mode():
                graph = extract_hard_graph(e.model, e.xB, e.yB, quota=(1, 3))
            assert digest(e.computational_state()) == before, 'All parameters, moments, RNG and samplers unchanged'
            margins = []
            for target, quota in enumerate(graph['quota']):
                ranked = sorted(enumerate(graph['removal_delta'][target]), key=lambda p: (-p[1], p[0]))
                assert len(ranked) == 210
                margins.append({'target': target, 'quota': quota,
                                'quota_boundary_margin': ranked[quota - 1][1] - ranked[quota][1],
                                'top_delta': ranked[0][1], 'last_selected_delta': ranked[quota - 1][1],
                                'first_unselected_delta': ranked[quota][1],
                                'positive_removal_deltas': sum(value > 0 for _, value in ranked),
                                'finite_precision_margin_not_calibrated_noise': True})
            records.append({'step': step, 'checkpoint': point['checkpoint'],
                            'saved_B_prediction': point['B_prediction'],
                            'A': point['A'], 'B': point['B'], 'counts': point['counts'],
                            'diagnostics': point['diagnostics'], 'graph': graph, 'ranking_margins': margins,
                            'saved_B_decode_exact': True, 'all_computational_state_unchanged': True,
                            'new_training_updates': 0})
        changes = []
        for before, after in zip(records, records[1:]):
            gb, ga = target_graph(before['graph']), target_graph(after['graph'])
            changes.append({'from_step': before['step'], 'to_step': after['step'],
                            'same_pair_lists': [a == b for a, b in zip(gb, ga)],
                            'same_pair_sets': [set(a) == set(b) for a, b in zip(gb, ga)],
                            'target_jaccard': [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(gb, ga)],
                            'target_symmetric_difference_counts': [len(set(a) ^ set(b)) for a, b in zip(gb, ga)]})
        torch.cuda.synchronize()
        result = {'schema': 'audited_GPU_FIT_B_PT_stability_v1', 'pass': True, 'arm': args.arm,
                  'freeze_sha256': freeze_sha, 'admission': worker.bound(admission_path),
                  'probe_source_sha256': worker.sha(__file__),
                  'source_report': worker.bound(report_path), 'source_audit': worker.bound(audit_path),
                  'records': records, 'adjacent_graph_changes': changes,
                  'selected_endpoint': None, 'scientific_updates': 0,
                  'query_features_read': False, 'query_truth_present': False,
                  'hard_training_admitted': False, 'seconds': time.time() - started,
                  'limits': ['B is FIT architecture-selection data, not independent validation.',
                             'One-pass deletion topology is conditional on each trained supernet, not retrained hard-graph quality.',
                             'Quota boundary margins are floating-point measured risk gaps, not calibrated uncertainty.',
                             'Stable selected edges alone do not prove convergence or superiority.']}
        worker.write(out / 'COMPLETED.json', result)
    except worker.AdministrativeStop as exc:
        worker.write(out / 'SUSPENDED.json', {'status': 'SUSPENDED_ADMINISTRATIVE', 'reason': str(exc),
                     'scientific_updates': 0, 'automatic_restart_allowed': False})
    except Exception as exc:
        worker.write(out / 'FAILED.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__': main()
