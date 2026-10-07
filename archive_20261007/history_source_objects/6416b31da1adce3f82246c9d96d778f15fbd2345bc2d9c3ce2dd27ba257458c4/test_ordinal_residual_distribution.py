import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tempfile
import unittest
import numpy as np
from ordinal_residual_distribution import fit_predict, OrdinalResidualDistribution, decreasing_projection


class OrdinalTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42);self.x=rng.normal(size=(60,5));self.x[:,-1]=np.arange(60)%2
        self.q=self.x[:8].copy();self.q[:,-1]=99;self.p=np.tile([500.,120.],(60,1));self.qp=self.p[:8]
        self.y=self.p+np.column_stack([10*self.x[:,0],3*self.x[:,1]])+rng.normal(0,.1,(60,2))
        self.names=['a','b','c','d','spout_no']

    def test_monotone_projection(self):
        a=decreasing_projection(np.array([[.8,.9,.2,.3],[.9,.8,.6,.1]]))
        self.assertTrue((np.diff(a,axis=1)<=0).all());np.testing.assert_allclose(a[0],[.85,.85,.25,.25])

    def test_isolated_distribution_and_save(self):
        for mode in ('time_categories','ordered_thresholds','joint_categories'):
            c={'mode':mode,'bins':7};f={'epochs':10,**c}
            a=fit_predict(c,self.x,self.y,self.p,self.q,self.qp,self.names,4,selected_settings=f)
            b=fit_predict(c,self.x,self.y,self.p,-self.q,self.qp,self.names,4,selected_settings=f)
            np.testing.assert_array_equal(a['train_prediction'],b['train_prediction'])
            prob=a['model'].probabilities(self.q,self.qp);np.testing.assert_allclose(prob.sum(1),1)
            self.assertTrue((prob>=0).all());np.testing.assert_array_equal(a['prediction'][:,0],self.qp[:,0])
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'m.pt';a['model'].save(p)
                np.testing.assert_array_equal(a['prediction'],OrdinalResidualDistribution.load(p).predict(self.q,self.qp))
            with self.assertRaises(ValueError):
                fit_predict(c,self.x,self.y,self.p,self.q,self.qp,self.names,4,selected_settings=f,selection_y=self.qp)

    def test_zero_epoch_parent(self):
        c={'mode':'time_categories','bins':7};a=fit_predict(c,self.x,self.y,self.p,self.q,self.qp,self.names,4,selected_settings={'epochs':0,**c})
        np.testing.assert_array_equal(a['prediction'],self.qp)


if __name__=='__main__':unittest.main()
