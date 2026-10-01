import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile
import unittest
import numpy as np
import torch
from unrolled_target_pc import fit_predict, UnrolledTargetPC


class UnrolledTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4); self.x = rng.normal(size=(70, 5)); self.x[:, -1] = np.arange(70)%2
        self.q = self.x[:8].copy(); self.q[:, -1] = 99
        self.p = np.tile([500., 120.], (70, 1)); self.qp = self.p[:8]
        self.y = self.p*(1+.06*self.x[:, :2]); self.names = ['a','b','c','d','spout_no']

    def test_inference_feedback_gradients_and_motion(self):
        c = {'attention': True, 'readout': 'unrolled'}
        m = UnrolledTargetPC(c, self.names, 3); tx = m.initialize(self.x, self.y, self.p)
        r, _ = m.infer(tx, train_graph=True)
        target = torch.tensor(self.y/self.p-1, dtype=torch.float32)
        (r-target).square().mean().backward()
        self.assertGreater(float(m.net.target[-1].weight.grad.abs().sum()), 0)
        o = fit_predict(c, self.x, self.y, self.p, self.q, self.qp, self.names, 3,
                        selected_settings={'epochs': 10, **c})
        pred, trace = o['model'].predict_with_steps(self.q, self.qp, steps=3, diagnostics=True)
        self.assertGreater(trace[-1]['target_movement'], 0)
        self.assertGreater(trace[-1]['latent_movement'], 0)
        self.assertLess(trace[-1]['energy'], trace[0]['energy'])
        np.testing.assert_array_equal(pred[:, 0], self.qp[:, 0])
        np.testing.assert_array_equal(o['model'].predict_with_steps(self.q, self.qp, steps=0), self.qp)

    def test_isolation_and_both_readouts_reproduce(self):
        for attention, readout in [(False, 'unrolled'), (True, 'amortized')]:
            c = {'attention': attention, 'readout': readout}; fixed = {'epochs': 5, **c}
            a = fit_predict(c, self.x, self.y, self.p, self.q, self.qp, self.names, 3, selected_settings=fixed)
            b = fit_predict(c, self.x, self.y, self.p, -self.q, self.qp, self.names, 3, selected_settings=fixed)
            for k, v in a['model'].net.state_dict().items(): self.assertTrue(torch.equal(v, b['model'].net.state_dict()[k]))
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)/'m.pt'; a['model'].save(p)
                np.testing.assert_array_equal(a['prediction'], UnrolledTargetPC.load(p).predict(self.q, self.qp))
            with self.assertRaises(ValueError):
                fit_predict(c, self.x, self.y, self.p, self.q, self.qp, self.names, 3, selection_y=self.qp, selected_settings=fixed)

    def test_zero_epoch_exact_parent(self):
        c = {'attention': False, 'readout': 'unrolled'}
        a = fit_predict(c, self.x, self.y, self.p, self.q, self.qp, self.names, 3, selected_settings={'epochs': 0, **c})
        np.testing.assert_array_equal(a['prediction'], self.qp)


if __name__ == '__main__': unittest.main()
