import unittest,tempfile
from pathlib import Path
import numpy as np
from functional_mixture_lad import FunctionalMixture,fit_predict

class FunctionalMixtureTests(unittest.TestCase):
    def setUp(self):
        self.names=['spout_no']+[f'expert_{i:02d}_contrast' for i in range(19)]+['actual_baseline_contrast']
        self.x=np.zeros((40,21));self.x[:,0]=np.r_[np.ones(20),np.full(20,2)]
        self.x[:,1]=.1;self.p=np.tile([500.,100.],(40,1));self.y=self.p.copy();self.y[:,1]+=5
    def test_simplex_solver_fits_achievable_function(self):
        m=FunctionalMixture({'geometry':'simplex'},self.names).fit(self.x,self.y,self.p)
        self.assertLess(np.abs(m.predict(self.x,self.p)-self.y).max(),1e-6)
        self.assertGreaterEqual(m.weights.min(),0);self.assertLessEqual(m.weights.sum(),1+1e-8)
    def test_conditional_groups_resolve_opposite_functions(self):
        y=self.y.copy();y[20:,1]=100
        m=FunctionalMixture({'geometry':'spout_simplex'},self.names).fit(self.x,y,self.p)
        self.assertLess(np.abs(m.predict(self.x,self.p)-y).max(),1e-6)
    def test_query_and_query_labels_cannot_change_refit(self):
        c={'geometry':'signed_affine'};fixed={'epochs':1,'geometry':'signed_affine'}
        a=fit_predict(c,self.x,self.y,self.p,self.x[:4],self.p[:4],self.names,0,selected_settings=fixed)
        b=fit_predict(c,self.x,self.y,self.p,self.x[:4]*99,self.p[:4],self.names,0,selected_settings=fixed)
        np.testing.assert_array_equal(a['train_prediction'],b['train_prediction'])
        with self.assertRaises(ValueError):fit_predict(c,self.x,self.y,self.p,self.x[:4],self.p[:4],self.names,0,selected_settings=fixed,selection_y=self.y[:4])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'m.joblib';a['model'].save(path)
            np.testing.assert_array_equal(a['prediction'],FunctionalMixture.load(path).predict(self.x[:4],self.p[:4]))

if __name__=='__main__':unittest.main()
