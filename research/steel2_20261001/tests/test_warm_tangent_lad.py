import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tempfile
import unittest
import numpy as np
import test_warm_channel_coupling as fixture_module
from warm_tangent_lad import fit_tangent,fit_predict,WarmTangentLAD,target_score_projection


class TangentTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixture_module.WarmExtensionTests();self.fixture.setUp()
    def tearDown(self):self.fixture.tearDown()
    def test_exact_physical_solver(self):
        x=np.column_stack([np.ones(20),np.linspace(-2,2,20)])
        y=x@np.array([.25,.75]);coefficient,value=fit_tangent(x,y)
        np.testing.assert_allclose(x@coefficient,y,rtol=0,atol=1e-8)
    def test_query_independent_basis_and_restore(self):
        f=self.fixture;c={**f.c,'family':'warm_tangent_lad','tangent_target':'expert'};fixed={'epochs':1,'tangent_target':'expert'}
        a=fit_predict(c,f.x,f.y,f.parent,f.x[:4],f.parent[:4],f.names,4,selected_settings=fixed)
        b=fit_predict(c,f.x,f.y,f.parent,f.x[:4]*99,f.parent[:4],f.names,4,selected_settings=fixed)
        np.testing.assert_array_equal(a['train_prediction'],b['train_prediction'])
        np.testing.assert_array_equal(a['model'].projection,b['model'].projection)
        np.testing.assert_array_equal(a['prediction'][:,0],f.parent[:4,0])
        p=f.d/'m.pt';a['model'].save(p)
        np.testing.assert_array_equal(a['prediction'],WarmTangentLAD.load(p).predict(f.x[:4],f.parent[:4]))
    def test_outer_labels_rejected_and_target_is_frozen(self):
        f=self.fixture;c={**f.c,'family':'warm_tangent_lad','tangent_target':'composition'}
        with self.assertRaises(ValueError):fit_predict(c,f.x,f.y,f.parent,f.x[:4],f.parent[:4],f.names,4,selected_settings={'epochs':1,'tangent_target':'composition'},selection_y=f.y[:4])
        with self.assertRaises(ValueError):fit_predict(c,f.x,f.y,f.parent,f.x[:4],f.parent[:4],f.names,4,selected_settings={'epochs':1,'tangent_target':'expert'})

    def test_supervised_score_selects_small_variance_signal(self):
        rng=np.random.default_rng(4);n=1000;signal=np.linspace(-1,1,n)
        design=np.column_stack([rng.normal(size=n)*1000,signal*.001,rng.normal(size=n)])
        projection,features,scores=target_score_projection(design,signal,dimensions=1)
        np.testing.assert_array_equal(features,[1]);self.assertGreater(scores[0],.99)
        np.testing.assert_allclose(design@projection,design[:,[1]])

    def test_supervised_projection_is_fitted_without_query(self):
        f=self.fixture;c={**f.c,'family':'warm_tangent_lad','tangent_target':'composition','basis_selection':'target_score'}
        fixed={'epochs':1,'tangent_target':'composition','basis_selection':'target_score'}
        a=fit_predict(c,f.x,f.y,f.parent,f.x[:4],f.parent[:4],f.names,4,selected_settings=fixed)
        b=fit_predict(c,f.x,f.y,f.parent,f.x[:4]*99,f.parent[:4],f.names,4,selected_settings=fixed)
        np.testing.assert_array_equal(a['model'].projection,b['model'].projection)
        np.testing.assert_array_equal(a['model'].training_feature_scores,b['model'].training_feature_scores)
        np.testing.assert_array_equal(a['train_prediction'],b['train_prediction'])


if __name__=='__main__':unittest.main()
