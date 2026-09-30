import unittest
import joblib
import tempfile
from pathlib import Path
import numpy as np
import alternative


class RobustLogTests(unittest.TestCase):
    def test_original_geometry_physical_weighted_LAD_has_decreasing_training_objective(self):
        rng=np.random.default_rng(177);names=['total_press_diff','upper_press_diff','lower_press_diff']+alternative.TAIL
        x=rng.normal(size=(110,len(names)));x[:,-2]=rng.integers(0,2,len(x))
        y=np.exp(4.7+.1*x[:,0]+rng.normal(size=len(x))*.04)
        fitted=alternative.fit_predict({'family':'robust_log_spline','loss':'physical_lad'},x[:90],y[:90],x[90:],names,iterations=5)
        objective=[r['penalized_log_training_objective'] for r in fitted['curves']]
        self.assertTrue(all(a>=b-1e-8 for a,b in zip(objective,objective[1:])))
        self.assertTrue(all('selection_wmape' not in row for row in fitted['curves']))
        np.testing.assert_allclose(fitted['model'].predict(x[90:91]),fitted['prediction'][:1],rtol=1e-10,atol=1e-10)

    def test_objective_and_saved_prediction(self):
        rng=np.random.default_rng(99)
        names=['total_press_diff','upper_press_diff','lower_press_diff']+alternative.TAIL
        x=rng.normal(size=(90,len(names)));x[:,-2]=rng.integers(0,2,90)
        y=np.exp(4.7+.05*x[:,0]+.07*x[:,3]+rng.normal(size=90)*.02)
        y[::17]*=1.5
        fitted=alternative.fit_predict({'family':'robust_log_spline','loss':'huber'},x[:70],y[:70],x[70:],names,iterations=4)
        objectives=[r['penalized_log_training_objective'] for r in fitted['curves']]
        self.assertTrue(all(a>=b-1e-9 for a,b in zip(objectives,objectives[1:])))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.joblib';joblib.dump(fitted['model'],p)
            np.testing.assert_array_equal(joblib.load(p).predict(x[70:]),fitted['prediction'])
        single=np.array([fitted['model'].predict(row[None])[0] for row in x[70:]])
        np.testing.assert_allclose(single,fitted['prediction'],rtol=1e-12,atol=1e-12)

if __name__=='__main__':unittest.main()
