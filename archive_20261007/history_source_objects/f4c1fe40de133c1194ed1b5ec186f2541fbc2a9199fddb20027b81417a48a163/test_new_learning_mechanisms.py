import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile
import unittest
import numpy as np
import torch
import center_scale_residual as cs
import crossfit_sensitivity as jac


class LearningBoundaries(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(9)
        self.x = g.normal(size=(72, 4)); self.qx = g.normal(size=(12, 4))
        self.p = np.tile([400., 120.], (72, 1)); self.qp = np.tile([400., 120.], (12, 1))
        self.y = self.p + self.x[:, :2]*[8., 3.]
        self.names = ['a', 'b', 'c', 'd']

    def test_center_scale_fixed_refit_and_save(self):
        for objective in ('student_t', 'lad'):
            config = {'objective': objective, 'task_weights': [0, 1]}
            fixed = {'epochs': 5, 'objective': objective}
            out = cs.fit_predict(config, self.x, self.y, self.p, self.qx, self.qp, self.names, 7, selected_settings=fixed)
            out2 = cs.fit_predict(config, self.x, self.y, self.p, -self.qx, self.qp, self.names, 7, selected_settings=fixed)
            for k, v in out['model'].net.state_dict().items():
                self.assertTrue(torch.equal(v, out2['model'].net.state_dict()[k]))
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/'m.pt'; out['model'].save(path)
                np.testing.assert_array_equal(out['prediction'], cs.CenterScaleResidual.load(path).predict(self.qx, self.qp))
            self.assertTrue(np.all(out['model'].conditional_scales(self.qx, self.qp) > 0))
            with self.assertRaises(ValueError):
                cs.fit_predict(config, self.x, self.y, self.p, self.qx, self.qp, self.names, 7,
                               selection_y=self.qp, selected_settings=fixed)

    def test_zero_epochs_are_exact_parent(self):
        for module, config, fixed in [(cs, {'objective': 'student_t'}, {'epochs': 0, 'objective': 'student_t'}),
                                      (jac, {'use_sensitivity': True}, {'epochs': 0, 'use_sensitivity': True})]:
            out = module.fit_predict(config, self.x, self.y, self.p, self.qx, self.qp, self.names, 7, selected_settings=fixed)
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/'m.pt'; out['model'].save(path)
                np.testing.assert_array_equal(out['prediction'], self.qp)
                np.testing.assert_array_equal(out['model'].__class__.load(path).predict(self.qx, self.qp), self.qp)

    def test_actual_jacobian_matches_finite_difference(self):
        teacher = jac.AuxiliaryTeacher().fit(self.x, self.y, 3, 3, lambda: None)
        ref = np.ones(4); point = np.zeros((1, 4)); h = .001
        derivative = teacher.evaluate(point, ref)[:, 2:].reshape(1, 2, 4)
        for j in range(4):
            plus = point.copy(); minus = point.copy(); plus[:, j] += h; minus[:, j] -= h
            numeric = (teacher.evaluate(plus, ref)[:, :2]-teacher.evaluate(minus, ref)[:, :2])/(2*h)
            np.testing.assert_allclose(numeric, derivative[:, :, j], atol=.0002, rtol=.02)

    def test_nominal_spout_has_no_continuous_derivative(self):
        x = self.x.copy(); x[:, 3] = np.arange(len(x)) % 2
        teacher = jac.AuxiliaryTeacher().fit(x, self.y, 3, 3, lambda: None, categorical_index=3)
        q = self.qx.copy(); q[:, 3] = 99
        function = teacher.evaluate(q, np.ones(4))
        np.testing.assert_array_equal(function[:, [5, 9]], np.zeros((len(q), 2)))
        restored = jac.AuxiliaryTeacher.restore(teacher.payload())
        np.testing.assert_array_equal(function, restored.evaluate(q, np.ones(4)))

    def test_crossfit_and_query_exclusion_serialization(self):
        config = {'use_sensitivity': True, 'teacher_epochs': 3}
        fixed = {'epochs': 10, 'use_sensitivity': True}
        out = jac.fit_predict(config, self.x, self.y, self.p, self.qx, self.qp, self.names, 11, selected_settings=fixed)
        out2 = jac.fit_predict(config, self.x, self.y, self.p, -self.qx, self.qp, self.names, 11, selected_settings=fixed)
        np.testing.assert_array_equal(out['model'].oof_counts, np.full(72, 2))
        self.assertEqual(len(out['model'].fit_manifest), 6)
        self.assertTrue(all(m['fit_query_disjoint'] for m in out['model'].fit_manifest))
        for a, b in zip(out['model'].teachers, out2['model'].teachers):
            for k, v in a.net.state_dict().items(): self.assertTrue(torch.equal(v, b.net.state_dict()[k]))
        np.testing.assert_array_equal(out['model'].predict(self.qx, self.qp), out2['model'].predict(self.qx, self.qp))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'m.pt'; out['model'].save(path)
            np.testing.assert_array_equal(out['prediction'], jac.SensitivityResidual.load(path).predict(self.qx, self.qp))
        with self.assertRaises(ValueError):
            jac.fit_predict(config, self.x, self.y, self.p, self.qx, self.qp, self.names, 11, selection_y=self.qp, selected_settings=fixed)


if __name__ == '__main__': unittest.main()
