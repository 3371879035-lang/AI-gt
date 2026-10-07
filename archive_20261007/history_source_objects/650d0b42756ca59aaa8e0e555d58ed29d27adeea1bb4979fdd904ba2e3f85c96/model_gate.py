"""Necessary toy gates for this original Transformer/PICNN composition."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'source'))
import torch
from model import Model, ARMS
from primitive import solve_argmin, target_derivatives


def main():
    a = argparse.ArgumentParser(); a.add_argument('--device', default='cpu'); args = a.parse_args()
    torch.set_num_threads(2); torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    d = args.device; records = {}; models = []
    torch.manual_seed(263003)
    x = torch.randn(7, 22, dtype=torch.float64, device=d)
    x[:, 21] = torch.arange(7, device=d) % 2
    y = torch.randn(7, 2, dtype=torch.float64, device=d) * .2
    tm = torch.tensor([7., 4.], dtype=torch.float64, device=d)
    ts = torch.tensor([.15, .25], dtype=torch.float64, device=d)
    unit = tm.exp()
    for arm in ARMS:
        torch.manual_seed(263003)
        m = Model(arm).to(d); m.eval(); models.append(m)
        z = m.predict_z(x)
        assert torch.equal(z, torch.zeros_like(z))
        assert len(m.state_dict()) == len(models[0].state_dict())
        assert all(torch.equal(v, models[0].state_dict()[k]) for k,v in m.state_dict().items())
    records['same_allocation_initial_tensors_and_zero_predictions_exact'] = True
    records['parameters_each'] = sum(p.numel() for p in models[0].parameters())
    for m in models:
        with torch.no_grad():
            m.energy.z_affine1.weight.normal_(0, .12)
            m.energy.z_affine2.weight.normal_(0, .12)
            m.energy.linear_head.weight.normal_(0, .08)
        arm = m.arm
        z = m.predict_z(x).detach()
        grouped = torch.cat([m.predict_z(x[:3]), m.predict_z(x[3:])]).detach()
        assert torch.allclose(z, grouped, atol=1e-9, rtol=1e-9)
        root = solve_argmin(m.energy, x)
        _, _, H = target_derivatives(m.energy, x, root.z)
        mineig = float(torch.linalg.eigvalsh(H).min())
        assert mineig >= 1 - 2e-10
        m.zero_grad(set_to_none=True)
        loss, diag = m.train_loss(x, y, tm, ts, unit); loss.backward()
        p = m.energy.linear_head.weight
        analytic = float(p.grad[0, 0]); before = float(p.detach()[0, 0]); eps=1e-5
        vals=[]
        for sign in (1,-1):
            with torch.no_grad(): p[0,0] = before + sign * eps
            vals.append(float(m.train_loss(x, y, tm, ts, unit)[0].detach()))
        with torch.no_grad(): p[0,0] = before
        fd = (vals[0] - vals[1]) / (2 * eps)
        assert abs(analytic - fd) < 2e-6 + 2e-4 * abs(fd), (arm, analytic, fd)
        condition_gradient = sum(float(p.grad.abs().sum()) for p in m.energy.condition1.parameters() if p.grad is not None)
        assert condition_gradient > 0
        m2 = Model(arm).to(d); m2.load_state_dict(m.state_dict()); m2.eval()
        assert torch.equal(m.predict_z(x), m2.predict_z(x))
        records[arm] = dict(diag)
        records[arm].update(gradient_FD_error=abs(analytic-fd), Transformer_gradient_l1=condition_gradient,
            query_group_max_error=float((z-grouped).abs().max()), target_Hessian_min_eigenvalue=mineig,
            stationarity=float(root.gradient_inf.max()), saved_state_prediction_exact=True)
    result = dict(passed=True, device=d, checks=records,
        scope='engineering toy only; no official FIT and no candidate score',
        energy_gap_is_not_NLL=True, direct_inactive_energy_not_equal_active_capacity=True)
    out = Path(__file__).parent / ('MODEL_GATE_'+d+'.json')
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__': main()
