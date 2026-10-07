import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile
import unittest
import numpy as np
import torch
from direct_spline_factors import fit_predict, DirectSplineFactors, FactorFunction


class SplineMechanism(unittest.TestCase):
    def test_factor_excludes_within_field_self_terms(self):
        model = FactorFunction(3, 4, 2, False)
        basis = torch.randn(8, 3, 4)
        token = torch.einsum('nfw,fwr->nfr', basis, model.factors)
        actual = model(basis)-(basis*model.main).sum((1, 2))-model.bias
        expected = sum((token[:, i]*token[:, j]).sum(1) for i in range(3) for j in range(i+1, 3))
        torch.testing.assert_close(actual, expected)

    def test_query_isolation_epoch_replay_and_nominal_save(self):
        rng = np.random.default_rng(4); x = rng.normal(size=(80, 4)); x[:, 3] = np.arange(80)%2
        qx = rng.normal(size=(13, 4)); qx[:, 3] = 99
        p = np.tile([450., 120.], (80, 1)); qp = np.tile([450., 120.], (13, 1))
        y = p.copy(); y[:, 1] *= np.exp(.08*x[:, 0]+.03*x[:, 1]*x[:, 2])
        names = ['a', 'b', 'c', 'spout_no']
        for rank, attention in [(0, False), (3, False), (3, True)]:
            config = {'rank': rank, 'attention': attention}
            fixed = {'epochs': 20, 'mixture': .5, **config}
            a = fit_predict(config, x, y, p, qx, qp, names, 8, selected_settings=fixed)
            b = fit_predict(config, x, y, p, -qx, qp, names, 8, selected_settings=fixed)
            for k, v in a['model'].net.state_dict().items(): self.assertTrue(torch.equal(v, b['model'].net.state_dict()[k]))
            np.testing.assert_array_equal(a['prediction'][:, 0], qp[:, 0])
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/'model.pt'; a['model'].save(path)
                np.testing.assert_array_equal(a['prediction'], DirectSplineFactors.load(path).predict(qx, qp))
            with self.assertRaises(ValueError):
                fit_predict(config, x, y, p, qx, qp, names, 8, selected_settings=fixed, selection_y=qp)


if __name__ == '__main__': unittest.main()
