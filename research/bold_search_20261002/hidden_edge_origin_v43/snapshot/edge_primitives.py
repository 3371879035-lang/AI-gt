"""Numerical prerequisites only: fixed FIT hidden spline edge coordinates.

This is not an official-data model or a complete KAN implementation. The original
affine/GELU expert will remain intact; nonlinear edge residuals start at zero.
"""
import io
import torch


def basis(u, degree=3, intervals=4):
    """Open-clamped uniform B-splines, explicit constant tails and right endpoint."""
    if degree not in (1, 3) or intervals + degree != 7:
        raise ValueError('Only the fixed seven-coordinate paired grammar')
    if not torch.isfinite(u).all():
        raise ValueError('Nonfinite spline inputs')
    x = u.clamp(0., 1.).unsqueeze(-1)
    internal = torch.linspace(0., 1., intervals + 1, dtype=u.dtype, device=u.device)[1:-1]
    knots = torch.cat((torch.zeros(degree + 1, dtype=u.dtype, device=u.device), internal,
        torch.ones(degree + 1, dtype=u.dtype, device=u.device)))
    b = ((x >= knots[:-1]) & (x < knots[1:])).to(u.dtype)
    for d in range(1, degree + 1):
        count = len(knots) - d - 1
        dl = knots[d:d + count] - knots[:count]
        dr = knots[d + 1:d + 1 + count] - knots[1:1 + count]
        left = torch.where(dl > 0, (x - knots[:count]) / torch.where(dl > 0, dl, 1.), 0.)
        right = torch.where(dr > 0, (knots[d + 1:d + 1 + count] - x) / torch.where(dr > 0, dr, 1.), 0.)
        b = left * b[..., :count] + right * b[..., 1:count + 1]
    endpoint = torch.zeros_like(b)
    endpoint[..., -1] = 1.
    return torch.where(x >= 1., endpoint, b)


class HiddenFITCoordinates:
    """Project a declared finite spline space away from FIT constant/linear terms.

Query uses these same stored statistics. Raw B-spline tails are constant; the
projected basis has an explicit affine tail from subtracting the FIT projection.
This is not orthogonality to every additive function or a global KAN theorem.
"""
    def __init__(self, hidden_fit, degree=3, intervals=4):
        x = hidden_fit.detach().to(torch.float64)
        if x.ndim != 3 or len(x) < 2 or not torch.isfinite(x).all():
            raise ValueError('Finite FIT [row,field,hidden-input] required')
        self.degree, self.intervals = degree, intervals
        self.lo = x.amin(0)
        self.span = x.amax(0) - self.lo
        self.constant = self.span <= 1e-12
        self.span = torch.where(self.constant, torch.ones_like(self.span), self.span)
        u = (x - self.lo) / self.span
        a = torch.stack((torch.ones_like(u), u), -1).permute(1, 2, 0, 3)
        b = basis(u, degree, intervals).permute(1, 2, 0, 3)
        self.projection = torch.linalg.pinv(a, rtol=1e-12) @ b

    def transform(self, x):
        if x.shape[1:] != self.lo.shape:
            raise ValueError('Hidden coordinate identity mismatch')
        lo, span = self.lo.to(x), self.span.to(x)
        u = (x - lo) / span
        a = torch.stack((torch.ones_like(u), u), -1)
        b = basis(u, self.degree, self.intervals)
        projected = torch.einsum('nfia,fiak->nfik', a, self.projection.to(x))
        return b - projected


def edge_delta(hidden, coefficients, coordinates):
    if coefficients.shape[:2] != hidden.shape[1:]:
        raise ValueError('Field/input edge schema mismatch')
    return torch.einsum('nfik,fiok->nfo', coordinates.transform(hidden), coefficients)


def checks():
    torch.set_num_threads(1)
    torch.manual_seed(43)
    names = []
    def passed(name):
        names.append(name)
    for d, g in ((1, 6), (3, 4)):
        x = torch.linspace(-.4, 1.4, 183, dtype=torch.float64)
        b = basis(x, d, g)
        assert b.shape == (183, 7) and torch.min(b) >= 0.
        assert torch.max(torch.abs(b.sum(-1) - 1.)) < 1e-12
        passed('probability partition and positivity degree' + str(d))
        ends = basis(torch.tensor([-.1, 0., 1., 1.1], dtype=torch.float64), d, g)
        assert torch.equal(ends[0], ends[1]) and torch.equal(ends[2], ends[3])
        assert ends[0, 0] == 1. and ends[-1, -1] == 1.
        passed('endpoints and constant raw tails degree' + str(d))
    x = torch.tensor([.117, .337, .613, .879], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda q: basis(q, 3, 4), (x,))
    passed('cubic derivative gradcheck away from knots')
    fit = torch.randn(83, 2, 3, dtype=torch.float64)
    coords = HiddenFITCoordinates(fit)
    u = (fit - coords.lo) / coords.span
    a = torch.stack((torch.ones_like(u), u), -1)
    residual = coords.transform(fit)
    assert torch.einsum('nfia,nfik->fiak', a, residual).abs().max() < 1e-11
    passed('FIT finite constant-linear projection orthogonality')
    c = torch.zeros(2, 3, 4, 7, dtype=torch.float64, requires_grad=True)
    old = torch.randn(83, 2, 4, dtype=torch.float64)
    assert torch.equal(old + edge_delta(fit, c, coords), old)
    passed('zero edge coefficients preserve original preactivation')
    loss = ((old + edge_delta(fit, c, coords)) ** 2).mean()
    loss.backward()
    assert c.grad.abs().sum() > 0.
    with torch.no_grad():
        c -= .1 * c.grad
    assert edge_delta(fit, c, coords).abs().sum() > 0.
    passed('actual coefficient gradients and nonlinear function movement')
    # Do not ask a centered difference to verify a derivative at a clamp corner.
    check_x = (coords.lo + .413 * coords.span).unsqueeze(0).clone().requires_grad_(True)
    check_c = c.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda q, v: edge_delta(q, v, coords), (check_x, check_c))
    passed('input and coefficient edge gradcheck')
    unchanged = [v.clone() for v in (coords.lo, coords.span, coords.projection)]
    query = torch.randn(11, 2, 3, dtype=torch.float64) * 4.
    y = edge_delta(query, c, coords)
    together = edge_delta(torch.cat((fit, query)), c, coords)[len(fit):]
    assert torch.allclose(y, together, rtol=1e-12, atol=1e-12)
    assert all(torch.equal(before, after) for before, after in zip(unchanged, (coords.lo, coords.span, coords.projection)))
    passed('query-group invariance and stored FIT map immutability')
    stream = io.BytesIO()
    torch.save(dict(coords=coords, coefficients=c.detach()), stream)
    stream.seek(0)
    saved = torch.load(stream, weights_only=False)
    assert torch.equal(edge_delta(query, saved['coefficients'], saved['coords']), y)
    passed('exact coordinate-coefficient serialization')
    constants = torch.ones(15, 2, 3, dtype=torch.float64)
    const_coords = HiddenFITCoordinates(constants)
    assert const_coords.transform(constants).abs().max() < 1e-12
    assert torch.isfinite(const_coords.transform(constants * 2.)).all()
    passed('constant-coordinate rank-deficient FIT handling')
    return names


if __name__ == '__main__':
    from common import ROOT, write, sha
    names = checks()
    write(ROOT / 'HIDDEN_EDGE_PRIMITIVE_GATE.json', dict(passed=True, numerical_checks=len(names),
        checks=names, source_sha256=sha(__file__), official_FIT_read=False,
        full_model_implemented=False, training_started=False, exact_KAN_implementation=False))
    print(dict(passed=True, numerical_checks=len(names), official_FIT_read=False))
