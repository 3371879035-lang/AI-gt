"""Tiny engineering checks. These tests do not establish competitive scores."""
import pickle
import unittest
import numpy as np
from rfm_model import create


def fixture():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(36, 5))
    t = 100 + 12*np.sin(x[:,0]+x[:,1]) + 4*x[:,2]*x[:,3]
    i = 300 + 0.8*(t-100) + 8*x[:,2] + 3*x[:,0]*x[:,4]
    return x, np.column_stack([i, t])


class TestRFM(unittest.TestCase):
    def test_kernel_gradient_finite_difference(self):
        x,y = fixture()
        for kernel in ["laplace", "rbf"]:
            m = create({"kernel":kernel,"mode":"full","iterations":3})
            m.fit(x,y,fixed=3,seed=4)
            z = m._standardize(x[:3]+0.173)
            grad = m.gradient_standardized(z)
            numerical = np.empty_like(grad)
            for feature in range(x.shape[1]):
                dz = np.zeros_like(z)
                dz[:,feature] = 1e-5
                numerical[:,:,feature] = (m._latent(z+dz)-m._latent(z-dz))/(2e-5)
            np.testing.assert_allclose(grad,numerical,atol=2e-6,rtol=2e-5)

    def test_psd_metric_actual_change_and_diagonal_control(self):
        x,y = fixture()
        for mode in ["diagonal","full","coupled"]:
            m = create({"mode":mode,"iterations":4})
            result = m.fit(x,y,fixed=4)
            self.assertGreaterEqual(np.linalg.eigvalsh(m.metric).min(),0.03-1e-10)
            self.assertGreater(result["curves"][-1]["metric_change"],1e-6)
            self.assertTrue(np.isfinite(m.predict(x)).all())
            self.assertTrue((m.predict(x)>0).all())
            if mode=="diagonal":
                np.testing.assert_array_equal(m.metric,np.diag(np.diag(m.metric)))
            else:
                self.assertGreater(np.linalg.norm(m.metric-np.diag(np.diag(m.metric))),1e-3)

    def test_fixed_refit_ignores_selection_features_and_labels(self):
        x,y = fixture()
        a,b = create({"iterations":4}),create({"iterations":4})
        a.fit(x,y,selection=(x[:8],y[:8]),fixed={"steps":3},seed=3)
        # Invalid selection is intentional: fixed fitting must not read it.
        b.fit(x,y,selection={"not_x":None},fixed={"steps":3},seed=3)
        for attr in ["metric","alpha","x_mean","x_scale","beta"]:
            np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
        np.testing.assert_array_equal(a.predict(x),b.predict(x))

    def test_selection_only_picks_existing_training_step(self):
        x,y = fixture()
        m = create({"iterations":4})
        result = m.fit(x[:28],y[:28],selection=(x[28:],y[28:]),seed=0)
        best = int(np.argmax([r["selection_score"] for r in result["curves"]]))+1
        self.assertEqual(result["steps"],best)
        fixed = create({"iterations":4})
        fixed.fit(x[:28],y[:28],fixed=best,seed=0)
        np.testing.assert_array_equal(m.metric,fixed.metric)
        np.testing.assert_array_equal(m.alpha,fixed.alpha)
        np.testing.assert_array_equal(m.predict(x),fixed.predict(x))

    def test_selection_change_does_not_update_metric_sequence(self):
        x,y = fixture()
        a,b = create({"iterations":4}),create({"iterations":4})
        ra=a.fit(x[:28],y[:28],selection=(x[28:],y[28:]),seed=9)
        rb=b.fit(x[:28],y[:28],selection=(1000*x[28:],200*y[28:]),seed=9)
        for u,v in zip(ra["curves"],rb["curves"]):
            self.assertEqual(u["eigenvalues"],v["eigenvalues"])
            self.assertEqual(u["metric_change"],v["metric_change"])
            self.assertEqual(u["train_score"],v["train_score"])

    def test_pickle_and_fixed_kernel_control(self):
        x,y = fixture()
        m = create({"mode":"fixed","kernel":"rbf","iterations":4})
        result=m.fit(x,y,fixed=5)
        self.assertEqual(result["steps"],1)
        np.testing.assert_array_equal(m.metric,np.eye(x.shape[1]))
        restored=pickle.loads(pickle.dumps(m))
        np.testing.assert_array_equal(m.predict(x),restored.predict(x))


if __name__ == "__main__":
    unittest.main(verbosity=2)
