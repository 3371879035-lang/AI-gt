"""Tiny empirical tangent geometry checks, not actual-data score evidence."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import pickle
import unittest
import numpy as np
import torch
from torch.func import functional_call
from legacy_kernel import JointKernel
from tangent_model import create, parameter_jacobian, TangentTeacher


def fixture():
    rng = np.random.default_rng(617)
    x = rng.normal(size=(24, 22))
    t = 120 * np.exp(.03 * x[:, 5] + .02 * x[:, 17])
    iron = 350 * np.exp(.04 * x[:, 0] + .35 * np.log(t / 120))
    return x[:18], np.c_[iron, t][:18], x[18:], np.c_[iron, t][18:]


class TangentTests(unittest.TestCase):
    def test_actual_GP_control_and_zero_tangent_are_byte_exact(self):
        x, y, q, _ = fixture()
        cfg = dict(base_steps=2, width=4, teacher='random', scope='full')
        parent = JointKernel(dict(kernel='imq', order=2, log_link=True, coupling='learned'))
        parent.fit(x, y, fixed=2, seed=7)
        for method in ('gp_control', 'tangent'):
            model = create(dict(cfg, method=method))
            info = model.fit(x, y, fixed=0, seed=7)
            self.assertEqual(info['steps'], 0)
            np.testing.assert_array_equal(parent.predict(q), model.predict(q))

    def test_parameter_derivative_not_input_derivative(self):
        torch.manual_seed(9)
        teacher = TangentTeacher(22, 4)
        x = torch.tensor(fixture()[0][:3], dtype=torch.float64)
        jac = parameter_jacobian(teacher, x, 'full')
        parameters = dict(teacher.named_parameters())
        name = 'hidden.0.weight'
        offset = 0  # first flattened parameter
        epsilon = 1e-6
        plus = {k: v.detach().clone() for k, v in parameters.items()}
        minus = {k: v.detach().clone() for k, v in parameters.items()}
        plus[name][0, 0] += epsilon
        minus[name][0, 0] -= epsilon
        numerical = (functional_call(teacher, plus, (x,)) - functional_call(teacher, minus, (x,))) / (2 * epsilon)
        np.testing.assert_allclose(jac[:, :, offset].numpy(), numerical.detach().numpy(), atol=1e-9, rtol=1e-6)

    def test_cross_output_covariance_and_PSD(self):
        torch.manual_seed(9)
        teacher = TangentTeacher(22, 4)
        x = torch.tensor(fixture()[0][:4], dtype=torch.float64)
        full = parameter_jacobian(teacher, x, 'full').numpy()
        head = parameter_jacobian(teacher, x, 'head').numpy()
        matrix = full.reshape(8, -1) @ full.reshape(8, -1).T
        self.assertGreaterEqual(np.linalg.eigvalsh(matrix).min(), -1e-9)
        self.assertGreater(np.linalg.norm(full[:, 0] @ full[:, 1].T), 1e-8)
        np.testing.assert_array_equal(head[:, 0] @ head[:, 1].T, 0.)

    def test_fixed_mode_query_perturbation_and_pickle(self):
        x, y, q, qy = fixture()
        for teacher, scope in [('random', 'head'), ('random', 'full'), ('fit', 'full')]:
            cfg = dict(method='tangent', teacher=teacher, scope=scope, width=4,
                       base_steps=2, teacher_steps=2, max_steps=10)
            a, b = create(cfg), create(cfg)
            ra = a.fit(x, y, selection=(q, qy), fixed=2, seed=9)
            rb = b.fit(x, y, selection=(q * 1000, qy * 99), fixed=2, seed=9)
            np.testing.assert_array_equal(a.predict(q), b.predict(q))
            np.testing.assert_array_equal(a.predict(q), pickle.loads(pickle.dumps(a)).predict(q))
            self.assertTrue(np.isfinite(a.predict(q)).all() and (a.predict(q) > 0).all())
            self.assertFalse(any('selection' in row for row in ra['curves']))
            self.assertEqual(ra['steps'], rb['steps'])

    def test_selection_only_chooses_posterior_checkpoint(self):
        x, y, q, qy = fixture()
        cfg = dict(method='tangent', teacher='fit', scope='full', width=4,
                   base_steps=2, teacher_steps=2, max_steps=10)
        a, b = create(cfg), create(cfg)
        ra = a.fit(x, y, selection=(q, qy), seed=2)
        rb = b.fit(x, y, selection=(q * 100, qy * 8), seed=2)
        self.assertEqual([r['training'] for r in ra['curves']], [r['training'] for r in rb['curves']])
        for pa, pb in zip(a.teacher.parameters(), b.teacher.parameters()):
            np.testing.assert_array_equal(pa.detach().numpy(), pb.detach().numpy())
        self.assertIn(ra['steps'], (0, 10))


if __name__ == '__main__':
    unittest.main(verbosity=2)
