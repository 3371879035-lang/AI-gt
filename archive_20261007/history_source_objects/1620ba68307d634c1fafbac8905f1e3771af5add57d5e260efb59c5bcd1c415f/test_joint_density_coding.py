import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile
import unittest
import numpy as np
import torch
from joint_density_coding import fit_predict, JointDensityCoding


class DensityCodingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42); self.x = rng.normal(size=(60, 5)); self.x[:, 4] = np.arange(60)%2
        self.qx = rng.normal(size=(9, 5)); self.qx[:, 4] = 99
        self.p = np.tile([500., 120.], (60, 1)); self.qp = np.tile([500., 120.], (9, 1))
        self.y = self.p*(1+.025*self.x[:, :2]+rng.normal(0, .01, (60, 2)))
        self.names = ['a', 'b', 'c', 'd', 'spout_no']

    def test_latent_target_energy_moves_and_zero_step_is_parent(self):
        c = {'attention': True, 'readout': 'pc_mode', 'task_weights': [0, 1]}
        o = fit_predict(c, self.x, self.y, self.p, self.qx, self.qp, self.names, 4,
                        selected_settings={'epochs': 10, 'attention': True, 'readout': 'pc_mode'})
        m = o['model']; pred, trace = m.predict_with_steps(self.qx, self.qp, steps=3, diagnostics=True)
        self.assertEqual(len(trace), 4)
        self.assertLess(trace[-1]['energy'], trace[0]['energy'])
        self.assertGreater(trace[-1]['target_movement'], 0)
        np.testing.assert_array_equal(m.predict_with_steps(self.qx, self.qp, steps=0), self.qp)
        np.testing.assert_array_equal(pred[:, 0], self.qp[:, 0])
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.net.parameters()))

    def test_query_isolation_and_both_readouts_save(self):
        for attention, readout in [(False, 'pc_mode'), (True, 'marginal_median')]:
            c = {'attention': attention, 'readout': readout, 'grid_points': 15}
            f = {'epochs': 5, 'attention': attention, 'readout': readout}
            a = fit_predict(c, self.x, self.y, self.p, self.qx, self.qp, self.names, 2, selected_settings=f)
            b = fit_predict(c, self.x, self.y, self.p, -self.qx, self.qp, self.names, 2, selected_settings=f)
            for k, v in a['model'].net.state_dict().items(): self.assertTrue(torch.equal(v, b['model'].net.state_dict()[k]))
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/'m.pt'; a['model'].save(path)
                np.testing.assert_array_equal(a['prediction'], JointDensityCoding.load(path).predict(self.qx, self.qp))
            with self.assertRaises(ValueError):
                fit_predict(c, self.x, self.y, self.p, self.qx, self.qp, self.names, 2, selected_settings=f, selection_y=self.qp)

    def test_zero_epoch_is_identity_and_nominal_unknown(self):
        c = {'attention': False, 'readout': 'pc_mode'}
        f = {'epochs': 0, 'attention': False, 'readout': 'pc_mode'}
        o = fit_predict(c, self.x, self.y, self.p, self.qx, self.qp, self.names, 2, selected_settings=f)
        np.testing.assert_array_equal(o['prediction'], self.qp)
        m = JointDensityCoding(c, self.names, 2); m.initialize(self.x, self.y, self.p)
        np.testing.assert_array_equal(m.raw(self.qx)[:, -2:], np.zeros((9, 2)))


if __name__ == '__main__': unittest.main()
