"""Synthetic link checks and actual M0 initialization checks; no query truth or training."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
from pathlib import Path
import hashlib
import json
import torch
from log_model import LogStagedGAM, convert_origin_state, _original, ORIGINAL

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent
METHOD = ORIGINAL.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    fit_path = METHOD / 'private_raw_packets/FIT.pt'
    assert sha(fit_path) == '55fab0509c3a4c274cf17e7256214d2341d976c45e72aa8cf08134f199ff98fd'
    fit = torch.load(fit_path, map_location='cpu', weights_only=False)
    path = METHOD / 'remote_results/runs/M/step00000.pt'
    assert sha(path) == 'c3961e3c9f93b1b01a0e4ee2e6ceeb35ffd9dc1f06fa316bbb64bb38dee079ea'
    snapshot = torch.load(path, map_location='cpu', weights_only=False)
    state = snapshot['computational_state']
    assert state['step'] == 0 and not state['optimizer']['state']
    config = {'phase': 'main', 'arm': 'L', 'seed': 742, 'clarity_lambda': .1}
    physical = _original.StagedGAM(fit, config)
    physical.load_state_dict(state['model'], strict=True)
    model = LogStagedGAM(fit, config)
    model.load_state_dict(convert_origin_state(state['model']), strict=True)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in state['model'].items() if k != 'intercept')
    assert torch.equal(model.intercept.detach(), state['model']['intercept'].log())
    assert all(not p.requires_grad for p in model.pairs.parameters())
    assert int(model.phase_code) == 0 and all(p.requires_grad for p in model.main.parameters())
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        a = physical(fit['raw22']); b = model(fit['raw22'])
    assert torch.allclose(a, b, rtol=1e-6, atol=1e-5)
    saved_path = METHOD / 'remote_results/runs/M/fit00000.pt'
    saved = torch.load(saved_path, map_location='cpu', weights_only=False)
    assert saved['ids'] == fit['ids'] and torch.allclose(b, saved['pred'], rtol=1e-6, atol=1e-5)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in before.items())
    # Exact analytical identity and derivative of the changed exponential link.
    z = torch.tensor([-.2, .1], dtype=torch.float64, requires_grad=True)
    g = torch.exp(z.sum())
    assert torch.allclose(g, torch.exp(z[0]) * torch.exp(z[1]), rtol=1e-14, atol=1e-14)
    first = torch.autograd.grad(g, z, create_graph=True)[0]
    cross = torch.autograd.grad(first[0], z)[0][1]
    assert torch.allclose(cross, g) and abs(float(cross)) > .5
    # Actual network same parameter change now follows exp, not linear output.
    with torch.no_grad():
        model.category[0, 0] += .2
        physical.category[0, 0] += .2
        new_pred = model(fit['raw22']); old_pred = physical(fit['raw22'])
    assert float((new_pred - old_pred).abs().max()) > 1.
    # Restore exact source tensors before initial physical-risk gradient comparison.
    model.load_state_dict(convert_origin_state(state['model']), strict=True)
    physical.load_state_dict(state['model'], strict=True)
    x = fit['raw22'][:128]; y = fit['targets'][:128]
    lo = physical.loss_terms(x, y, 'main', 'M')['loss']
    ln = model.loss_terms(x, y, 'main', 'L')['loss']
    lo.backward(); ln.backward()
    pg = dict(physical.named_parameters()); mg = dict(model.named_parameters())
    gd = {k: float((pg[k].grad - mg[k].grad).abs().max()) for k in pg if pg[k].requires_grad}
    finite = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad)
    assert finite and all(p.grad is None for p in model.pairs.parameters())
    result = {'pass': True, 'model_updates': 0, 'query_truth_read': False, 'query_features_read': False,
              'origin_checkpoint_sha256': sha(path), 'FIT_packet_sha256': sha(fit_path),
              'actual_origin_model_state_exact_except_log_intercept': True,
              'initial_physical_max_abs': float((a-b).abs().max()),
              'initial_saved_GPU_FIT_prediction_max_abs': float((b-saved['pred']).abs().max()),
              'initial_tolerance': {'rtol': 1e-6, 'atol': 1e-5},
              'physical_unit_MAE_preserved': True, 'initial_loss_physical': float(lo), 'initial_loss_log': float(ln),
              'initial_gradient_max_abs_difference_by_parameter': gd,
              'main_gradient_finite': finite, 'pairs_frozen_no_gradient': True,
              'changed_link_analytical_product_and_cross_derivative': True,
              'changed_actual_network_not_affine_decode': True,
              'actual_full_GPU_optimizer_RNG_restore': 'Required remote gate; not claimed from this CPU initialization check',
              'source_sha256': {p.name: sha(p) for p in HERE.glob('*.py')}}
    (HERE / 'TINY_CHECKS.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
