"""Necessary synthetic isolation, optimizer-role and complete-state checks only."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
from pathlib import Path
import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import torch
from nas_engine import Engine, HardEngine, stratified_split
from nas_model import PAIRS
from state_tools import digest

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent


def synthetic():
    generator = torch.Generator().manual_seed(81)
    x = torch.randn((24, 22), generator=generator)
    x[:, 21] = torch.tensor([0., 1.] * 12)
    y = torch.stack((500. * torch.exp(.12*x[:, 0] + .05*x[:, 1]),
                     120. * torch.exp(.08*x[:, 2] - .04*x[:, 3])), dim=1)
    return {'raw22': x, 'targets': y, 'ids': ['synthetic_%02d' % j for j in range(24)],
            'feature_names': ['feature_%02d' % j for j in range(21)] + ['spout_no'],
            'scope': 'synthetic_engine_check'}


def graph(which):
    choices = [(0, 0), (1, 1), (1, 2), (1, 3)] if which == 0 else [(0, 209), (1, 6), (1, 19), (1, 99)]
    return {'schema': 'hard_interaction_graph_v1', 'quota': [1, 3],
            'edges': [{'target': t, 'pair_id': e, 'fields': list(PAIRS[e])} for t, e in choices]}


def fresh_resume(tmp, kind, engine, origin, expected_event, from_step, config, g=None):
    payload = {'kind': kind, 'fit': synthetic(), 'config': config, 'binding': {'synthetic': True},
               'snapshot': origin, 'from_step': from_step, 'max_updates': from_step+1, 'graph': g}
    inp = tmp / 'resume_input.pt'; out = tmp / 'resume_output.pt'
    torch.save(payload, inp)
    result = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(Path(__file__).resolve()),
                             '--resume', str(inp), '--output', str(out)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    restored = torch.load(out, map_location='cpu', weights_only=False)
    assert restored['state_digest'] == digest(engine.computational_state())
    assert restored['event'] == expected_event
    assert torch.equal(restored['prediction'], engine.predict(synthetic()['raw22']))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--resume', type=Path); ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if args.resume:
        p = torch.load(args.resume, map_location='cpu', weights_only=False)
        if p['kind'] == 'search':
            e = Engine(p['fit'], p['config'], p['binding'], device='cpu', max_updates=p['max_updates'])
        else:
            e = HardEngine(p['fit'], p['graph'], p['config'], p['binding'], device='cpu', max_updates=p['max_updates'])
        e.restore(p['snapshot'], p['from_step']); event = e.update()
        torch.save({'state_digest': digest(e.computational_state()), 'event': event,
                    'prediction': e.predict(p['fit']['raw22'])}, args.output)
        return
    started = time.time(); checks = []
    fit = synthetic(); binding = {'synthetic': True}; cfg = {'arm': 'L', 'seed': 742}
    split = stratified_split(fit); changed = copy.deepcopy(fit)
    changed['targets'][split['B_indices']] *= 100.
    assert stratified_split(changed) == split
    assert len(split['A_ids']) == len(split['B_ids']) == 12
    checks.append('split depends only on feature category and IDs, balanced disjoint/exhaustive')
    e = Engine(fit, cfg, binding, device='cpu', max_updates=52)
    other = Engine(changed, cfg, binding, device='cpu', max_updates=3)
    assert digest(e.model.state_dict()) == digest(other.model.state_dict())
    assert torch.equal(e.model.fit_mean, e.xA[:, :21].mean(0))
    assert torch.equal(e.model.fit_units, e.yA.abs().mean(0))
    checks.append('changing all B labels leaves A statistics, initial W and alpha exact')
    # Changing B labels cannot affect either warmup A-only update or Adam W moments.
    ev1 = e.update(); ev1b = other.update()
    assert ev1 == ev1b and digest(e.optimizerW.state_dict()) == digest(other.optimizerW.state_dict())
    assert digest(e.model.state_dict()) == digest(other.model.state_dict())
    assert not e.optimizerA.state and all(torch.count_nonzero(p) == 0 for p in e.alpha)
    checks.append('warmup W step unaffected by B labels; alpha and alpha moments unchanged')
    with tempfile.TemporaryDirectory(prefix='ai_gt_nas_engine_') as directory:
        tmp = Path(directory)
        e.update(); origin2 = e.snapshot(); event3 = e.update()
        fresh_resume(tmp, 'search', e, origin2, event3, 2, cfg)
        checks.append('search fresh-process 2-to3 complete W/alpha Adam/RNG/A-B sampler/event/pred exact')
        # Complete the actual declared warmup; no artificial counter assignment.
        while e.step < 50:
            e.update()
        at50 = e.snapshot(); weights50 = digest(e.W); alpha50 = digest(e.alpha)
        event51 = e.update()
        assert event51['alpha_event']['performed'] and event51['alpha_event']['applied']
        assert event51['alpha_event']['alpha_gradient_norm'] > 0
        assert e.alpha_updates == 1 and e.B_gradient_evaluations == 1
        assert digest(e.alpha) != alpha50 and digest(e.W) != weights50
        assert event51['alpha_event']['W_and_moments_and_statistics_unchanged']
        assert event51['alpha_and_moments_and_statistics_unchanged_by_W']
        checks.append('after real50warmup alpha sensitivity nonzero; alpha step freezes W/moments/stats and W step freezes alpha/moments/stats')
        origin51 = e.snapshot(); event52 = e.update()
        fresh_resume(tmp, 'search', e, origin51, event52, 51, cfg)
        checks.append('search post-warmup fresh-process 51-to52 both active Adams and B sampler exact')
        # Uniform arm starts and trains from its own fresh exact origin with same row streams.
        uniform = Engine(fit, {'arm': 'U', 'seed': 742}, binding, device='cpu', max_updates=51)
        for _ in range(50): uniform.update()
        assert digest(uniform.W) == weights50
        assert digest(uniform.optimizerW.state_dict()) == digest(at50['computational_state']['optimizerW'])
        assert torch.equal(uniform.sampler_A.get_state(), at50['computational_state']['sampler_A'])
        before = digest(uniform.alpha); before_opt = digest(uniform.optimizerA.state_dict())
        uniform51 = uniform.update()
        assert uniform51['alpha_event']['alpha_gradient_norm'] == event51['alpha_event']['alpha_gradient_norm']
        assert uniform51['alpha_event']['B_MAE_FIT_units'] == event51['alpha_event']['B_MAE_FIT_units']
        assert uniform51['alpha_event']['B_indices_sha256'] == event51['alpha_event']['B_indices_sha256']
        assert uniform51['A_indices_sha256'] == event51['A_indices_sha256']
        assert not uniform51['alpha_event']['applied'] and uniform.alpha_updates == 0
        assert digest(uniform.alpha) == before and digest(uniform.optimizerA.state_dict()) == before_opt
        checks.append('uniform control computes identical first B gradient then discards it; alpha/moments exact, A/B row streams paired')
        before_eval = digest(uniform.computational_state()); uniform.evaluate_AB()
        assert digest(uniform.computational_state()) == before_eval
        checks.append('A/B evaluation and features-only inference preserve entire state')
        h0 = HardEngine(fit, graph(0), {'seed': 742}, binding, device='cpu', max_updates=3)
        h1 = HardEngine(fit, graph(1), {'seed': 742}, binding, device='cpu', max_updates=3)
        assert h0.initial_parameter_digest == h1.initial_parameter_digest
        assert torch.equal(h0.predict(fit['raw22']), h1.predict(fit['raw22']))
        assert sum(p.numel() for p in h0.model.parameters()) == sum(p.numel() for p in h1.model.parameters())
        assert not list(h0.model.arch_parameters()) and not h0.optimizerW.state
        assert h0.initial_parameter_digest != digest({n:p for n,p in e.model.named_parameters()})
        first0 = h0.update(); first1 = h1.update()
        assert first0['batch_indices_sha256'] == first1['batch_indices_sha256']
        checks.append('hard graphs have identical fresh four-slot tensors/function/parameter count/row stream, empty Adam, no alpha or supernet inheritance')
        h0.update(); hard2 = h0.snapshot(); hard3 = h0.update()
        fresh_resume(tmp, 'hard', h0, hard2, hard3, 2, {'seed': 742}, graph(0))
        checks.append('hard fresh-process2-to3 model/Adam/allRNG/sampler/event/pred exact')
        extended = HardEngine(fit, graph(0), {'seed': 742}, binding, device='cpu', max_updates=4)
        extended.restore(h0.snapshot(), 3); extended.update(); assert extended.step == 4
        checks.append('independent cap extends without altering origin immutable recipe or restarting state')
    result = {'pass': True, 'checks': checks, 'check_count': len(checks), 'seconds': time.time()-started,
              'synthetic_only': True, 'official_data_read': False, 'query_truth_read': False,
              'GPU_gate_not_claimed': True,
              'pre_freeze_test_repair': 'Initial feature mean assertion compared21 model means with22 raw columns; corrected check to continuous21 only. No model or training formula changed.',
              'L_first_alpha_gradient_norm': event51['alpha_event']['alpha_gradient_norm'],
              'L_counts52': e.counts, 'U_counts51': uniform.counts,
              'source_sha256': {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (HERE/'nas_engine.py', HERE/'nas_model.py', HERE/'state_tools.py', Path(__file__))}}
    (HERE/'ENGINE_CHECKS.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
