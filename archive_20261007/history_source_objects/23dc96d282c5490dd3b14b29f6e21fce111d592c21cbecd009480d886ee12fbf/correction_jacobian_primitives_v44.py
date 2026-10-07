"""Numerical-only primitives for FIT correction-function Jacobian risk.

Scalar predictions must be row-separable; no batch normalization or cross-row
context is permitted in this derivative. No official files are read here.
"""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import torch
torch.set_num_threads(1)


def correction_penalty(continuous, correction, unit):
    if continuous.ndim != 2 or correction.shape != (len(continuous),):
        raise ValueError('Continuous matrix and one row-separable scalar per row required')
    if not continuous.requires_grad or not float(unit) > 0:
        raise ValueError('Input gradient and positive frozen FIT unit required')
    jacobian, = torch.autograd.grad((correction / float(unit)).sum(), continuous,
        create_graph=True, retain_graph=True)
    if not torch.isfinite(jacobian).all():
        raise FloatingPointError('Invalid correction Jacobian')
    return .5 * jacobian.square().sum(1).mean(), jacobian


def regularized_risk(bare_loss, continuous, correction, unit, coefficient):
    if coefficient < 0:
        raise ValueError('Negative risk coefficient')
    if coefficient == 0:
        return bare_loss
    penalty, _ = correction_penalty(continuous, correction, unit)
    return bare_loss + float(coefficient) * penalty


def numerical_checks():
    dtype = torch.float64
    z = torch.tensor([[.3, -.4], [.7, .2], [-.5, .6]], dtype=dtype, requires_grad=True)
    theta = torch.tensor([.4, -.7], dtype=dtype, requires_grad=True)
    correction = theta[0] * z[:, 0].square() + theta[1] * z[:, 1]
    energy, jac = correction_penalty(z, correction, 2.)
    expected_jac = torch.stack((theta[0] * z[:, 0], theta[1].expand(len(z)) / 2), 1)
    torch.testing.assert_close(jac, expected_jac, atol=1e-13, rtol=1e-13)
    checks = ['analytic_scalar_polynomial_Jacobian']
    gradient, = torch.autograd.grad(energy, theta, retain_graph=True)
    expected = torch.stack((theta[0] * z[:, 0].square().mean(), theta[1] / 4))
    torch.testing.assert_close(gradient, expected, atol=1e-13, rtol=1e-13)
    checks.append('analytic_mixed_input_parameter_double_backward')
    linear = (z * theta).sum(1)
    e, _ = correction_penalty(z, linear, 1.)
    torch.testing.assert_close(e, .5 * theta.square().sum(), atol=1e-13, rtol=1e-13)
    checks.append('linear_reduces_to_parameter_L2')
    def energy_function(zz, tt):
        delta = torch.sin(zz[:, 0] * tt[0]) + zz[:, 1].square() * tt[1]
        return correction_penalty(zz, delta, 1.7)[0]
    if not torch.autograd.gradcheck(energy_function, (z, theta), eps=1e-6, atol=2e-6, rtol=1e-4):
        raise ValueError('Second derivative gradcheck')
    checks.append('energy_input_and_parameter_gradcheck')
    frozen = torch.tensor([.8, -.2], dtype=dtype, requires_grad=False)
    learned = frozen.clone().requires_grad_(True)
    delta = (z * learned).sum(1) - (z * frozen).sum(1)
    e, j = correction_penalty(z, delta, 1.)
    if e.item() != 0 or j.abs().max().item() != 0 or frozen.requires_grad:
        raise ValueError('Reference input derivative was omitted')
    checks.append('frozen_parameter_reference_keeps_input_derivative')
    category = torch.tensor([1., 2., 1.], dtype=dtype)
    delta = theta[0] * z[:, 0].square() + category * theta[1]
    _, j = correction_penalty(z, delta, 1.)
    torch.testing.assert_close(j[:, 1], torch.zeros(len(z), dtype=dtype), atol=0, rtol=0)
    checks.append('category_is_fixed_not_a_differentiated_coordinate')
    full, _ = correction_penalty(z, torch.sin(z @ theta), 1.)
    pieces = []
    for index in (slice(0, 1), slice(1, 3)):
        part = z[index].detach().clone().requires_grad_(True)
        pieces.append(correction_penalty(part, torch.sin(part @ theta), 1.)[0] * len(part))
    torch.testing.assert_close(full, sum(pieces) / len(z), atol=1e-13, rtol=1e-13)
    checks.append('row_separable_grouped_energy_invariance')
    bare = torch.abs((z * theta).sum(1) - .3).mean()
    identity = regularized_risk(bare, None, None, 1., 0.)
    if identity is not bare:
        raise ValueError('Zero coefficient changed ordinary objective')
    checks.append('zero_coefficient_exact_ordinary_objective_object')
    return dict(passed=True, numerical_checks=len(checks), checks=checks,
        official_FIT_read=False, complete_expert_model_implemented=False,
        independently_frozen=False, actual_training_started=False,
        row_separable_scalar_assumption=True, category_excluded_from_coordinates=True)


if __name__ == '__main__':
    from common import ROOT, write, sha
    result = numerical_checks()
    result['source_sha256'] = sha(__file__)
    write(ROOT / 'CORRECTION_JACOBIAN_PRIMITIVE_GATE.json', result)
    print(result)
