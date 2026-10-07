import tempfile
from pathlib import Path
import unittest
import numpy as np
import local_polynomial as local

NAMES=['x'+str(i) for i in range(21)]+['spout_no']

class LocalContracts(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(100,22));x[:,-1]=1
        y=np.column_stack((500+20*x[:,0]+15*x[:,1],125+5*x[:,2]))
        return x,y
    def test_affine_taylor_removes_mean_bias_and_roundtrip(self):
        x,y=self.data();kwargs=dict(selection_y=y[80:])
        a=local.fit_predict({'neighbors':65,'ridge':1e-6},x[:80],y[:80],None,x[80:],None,NAMES,0,**kwargs)
        b=local.fit_predict({'neighbors':65,'readout':'mean'},x[:80],y[:80],None,x[80:],None,NAMES,0,**kwargs)
        self.assertLess(np.abs(a['prediction']-y[80:]).mean(),np.abs(b['prediction']-y[80:]).mean()*.01)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt';a['model'].save(p);m=local.LocalPolynomial.load(p)
            np.testing.assert_array_equal(a['prediction'],m.predict(x[80:]))
    def test_held_query_labels_do_not_enter_solver(self):
        x,y=self.data();fit=(dict(neighbors=65),x[:80],y[:80],None,x[80:],None,NAMES,0)
        a=local.fit_predict(*fit,selection_y=y[80:]);b=local.fit_predict(*fit,selection_y=y[80:]+1e6)
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        self.assertEqual(len(a['model'].z),80)
    def test_self_context_is_excluded(self):
        x,y=self.data();r=local.fit_predict({'readout':'mean','neighbors':65},x[:80],y[:80],None,x[80:],None,NAMES,0,selection_y=y[80:]);m=r['model']
        before=m.predict(x[:1],exclude=np.array([0]));m.y[0]+=1e6
        after=m.predict(x[:1],exclude=np.array([0]));np.testing.assert_array_equal(before,after)
    def test_refit_label_contract(self):
        x,y=self.data()
        with self.assertRaisesRegex(ValueError,'never both'):local.fit_predict({},x,y,None,x,None,NAMES,0,selection_y=y,selected_settings={'epochs':1})

if __name__=='__main__':unittest.main()
