import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from denoised_anchor_pc import DenoisedAnchorPC, fit_predict


class DenoisingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(101)
        self.x = rng.normal(size=(36, 8)); self.qx = rng.normal(size=(9, 8))
        self.p = np.tile([500., 125.], (len(self.x), 1)); self.qp = np.tile([500., 125.], (len(self.qx), 1))
        self.y = self.p.copy(); self.y[:, 1] += self.x[:, 0]
        self.cfg = {'origin': 'parent', 'attention': True, 'dim': 8, 'task_weights': [0, 1],
                    'target_steps': 3, 'pretrain_epochs': 2, 'batch_size': 36, 'eval_every': 1}

    def test_frozen_representation_and_save_load(self):
        fixed = {'epochs': 2, 'target_steps': 3, 'origin': 'parent', 'pretrain_epochs': 2}
        args = (self.cfg, self.x, self.y, self.p, self.qx, self.qp, list('abcdefgh'), 101)
        result = fit_predict(*args, selected_settings=fixed)
        changed = fit_predict(*args[:4], self.qx * 10, *args[5:], selected_settings=fixed)
        for name, parameter in result['model'].network.named_parameters():
            self.assertEqual(parameter.requires_grad, name.startswith(('initial_head.', 'group_target_heads.')))
            np.testing.assert_array_equal(parameter.detach().numpy(), changed['model'].network.state_dict()[name].numpy())
        np.testing.assert_array_equal(result['prediction'][:, 0], self.qp[:, 0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.pt'; result['model'].save(path)
            np.testing.assert_array_equal(DenoisedAnchorPC.load(path).predict(self.qx, self.qp), result['prediction'])
        with self.assertRaisesRegex(ValueError, 'query labels'):
            fit_predict(*args, selected_settings=fixed, selection_y=self.qp)

    def test_zero_physical_epoch_preserves_exact_parent(self):
        result = fit_predict(self.cfg, self.x, self.y, self.p, self.qx, self.qp,
                             list('abcdefgh'), 101, selected_settings={'epochs': 0, 'pretrain_epochs': 2})
        np.testing.assert_array_equal(result['prediction'], self.qp)
        p, curve = result['model'].predict_with_steps(self.qx, self.qp, steps=3, diagnostics=True)
        self.assertEqual(len(curve), 4)
        np.testing.assert_array_equal(p, self.qp)


if __name__ == '__main__': unittest.main()
