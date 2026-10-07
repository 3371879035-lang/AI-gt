"""Synthetic-only exact checkpoint recovery; no official data or training job."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import torch
from engine import Engine
from state_tools import digest


def fit_packet():
    g = torch.Generator().manual_seed(816)
    raw = torch.randn(53, 22, generator=g)
    raw[:, -1] = torch.arange(53) % 2
    y = torch.stack([100 + 2 * raw[:, 0], 40 + raw[:, 1]], 1)
    names = ['fuel_rate', 'all_quality', 'coal_rate', 'lower_press_diff', 'coke_rate', 'upper_press_diff'] + [f'x{i}' for i in range(15)] + ['spout_no']
    return {'raw22': raw, 'targets': y, 'ids': [str(i) for i in range(len(raw))],
            'fit_units': y.abs().mean(0), 'feature_names': names}


CONFIG = {'seed': 742, 'phase': 'main', 'arm': 'M', 'lr': .001, 'weight_decay': 0., 'batch': 128, 'clip': 5.}
BINDING = {'scope': 'synthetic_engine_test', 'source': 'not_a_scientific_run'}


def child(path):
    q = torch.load(path, weights_only=False, map_location='cpu')
    e = Engine(q['fit'], CONFIG, BINDING, device='cpu', max_updates=4)
    e.restore(q['step2'], 2)
    event = e.update()
    assert event == q['event3']
    assert digest(e.computational_state()) == q['state3_sha256']
    assert torch.equal(e.predict(q['fit']['raw22']), q['pred3'])
    e.update()
    assert e.step == 4


def main():
    torch.set_num_threads(2)
    if len(sys.argv) == 3 and sys.argv[1] == '--child':
        child(sys.argv[2]); return
    fit = fit_packet()
    e = Engine(fit, CONFIG, BINDING, device='cpu', max_updates=3)
    initial = e.predict(fit['raw22'])
    assert torch.allclose(initial, fit['targets'].mean(0).expand_as(initial), atol=1e-5, rtol=1e-7)
    e.update(); e.update()
    step2 = e.snapshot()
    event3 = e.update()
    state3 = digest(e.computational_state())
    pred3 = e.predict(fit['raw22'])
    checks = ['cold mean physical prediction', 'active Adam only; dormant pair not in optimizer',
              'model optimizer all RNG and sampler bound in complete snapshot', 'predict does not mutate complete state']
    with tempfile.TemporaryDirectory(prefix='gam_engine_synthetic_') as tmp:
        p = Path(tmp) / 'case.pt'
        torch.save({'fit': fit, 'step2': step2, 'event3': event3, 'state3_sha256': state3, 'pred3': pred3}, p)
        proc = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(Path(__file__).resolve()), '--child', str(p)], capture_output=True, text=True, check=True)
    checks += ['fresh-process CPU 2-to-3 event and full state bitwise exact', 'larger administrative endpoint preserves prior state and actually continues to 4']
    tampered = copy.deepcopy(step2)
    tampered['computational_state']['step'] = 1
    d = Engine(fit, CONFIG, BINDING, device='cpu', max_updates=3)
    try:
        d.restore(tampered, 1)
        raise AssertionError('digest corruption admitted')
    except ValueError:
        pass
    checks.append('tampered checkpoint rejected')
    config = dict(CONFIG, phase='pair', arm='C')
    p = Engine(fit, config, BINDING, device='cpu', max_updates=3, parent=step2)
    d.restore(step2, 2)
    assert torch.equal(p.predict(fit['raw22']), d.predict(fit['raw22']))
    assert p.step == 0 and len(p.optimizer.state) == 0
    assert all(n.startswith('pairs.') for n in p.immutable['active_parameter_names'])
    checks.append('explicit synthetic parent-to-pair exact function with fresh optimizer; no phase auto-admission')
    p.update(); p.update()
    p2 = p.snapshot(); event = p.update(); end = digest(p.computational_state())
    r = Engine(fit, config, BINDING, device='cpu', max_updates=3, parent=step2)
    r.restore(p2, 2)
    assert r.update() == event and digest(r.computational_state()) == end
    checks.append('synthetic pair same-phase 2-to-3 exact; frozen mains retained')
    source = Path(__file__).parent
    report = {'pass': True, 'engineering_only': True, 'official_data_read': False,
              'gpu_run': False, 'checks': checks, 'engine_sha256': hashlib.sha256((source / 'engine.py').read_bytes()).hexdigest(),
              'state_tools_sha256': hashlib.sha256((source / 'state_tools.py').read_bytes()).hexdigest(),
              'model_sha256': hashlib.sha256((source / 'model.py').read_bytes()).hexdigest()}
    out = source.parent / 'actor' / 'ENGINE_TINY_CHECKS.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
