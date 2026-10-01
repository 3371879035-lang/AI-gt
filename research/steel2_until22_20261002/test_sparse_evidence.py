import tempfile
from pathlib import Path
import unittest
import numpy as np
import sparse_evidence as model
NAMES=['x'+str(i) for i in range(21)]+['spout_no']
ROOT=Path(__file__).resolve().parent

class EvidenceContracts(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(81);x=rng.normal(size=(60,22));x[:,-1]=rng.integers(1,4,60)
        y=np.c_[500+20*x[:,0]+5*x[:,1]*x[:,2],125+6*x[:,1]];p=y+np.c_[2*x[:,3],x[:,4]]
        return x,y,p
    def test_query_targets_and_population_do_not_affect_posterior(self):
        x,y,p=self.data();c=dict(max_iter=25)
        a=model.fit_predict(c,x[:40],y[:40],None,x[40:],None,NAMES,81,selection_y=y[40:])
        b=model.fit_predict(c,x[:40],y[:40],None,x[40:]*99,None,NAMES,81,selection_y=y[40:]+1e5)
        for m,n in zip(a['model'].models,b['model'].models):np.testing.assert_array_equal(m.coef_,n.coef_)
        np.testing.assert_array_equal(a['model'].center,b['model'].center)
        self.assertFalse(a['selected_settings']['query_or_selection_used_for_evidence'])
    def test_interaction_basis_contains_cross_and_nominal_gate(self):
        x,y,p=self.data();a=model.fit_predict(dict(interactions=True,max_iter=25),x[:40],y[:40],None,x[40:],None,NAMES,81,selection_y=y[40:])
        b=model.fit_predict(dict(interactions=False,max_iter=25),x[:40],y[:40],None,x[40:],None,NAMES,81,selection_y=y[40:])
        self.assertGreater(a['model'].basis(x).shape[1],b['model'].basis(x).shape[1]+200)
        q=x[40:].copy();q[:,-1]=999
        self.assertTrue(np.isfinite(a['model'].predict(q)).all())
    def test_residual_parent_readded_once_and_save_load(self):
        x,y,p=self.data();c=dict(target_mode='parent_residual',max_iter=25)
        a=model.fit_predict(c,x[:40],y[:40],p[:40],x[40:],p[40:],NAMES,81,selected_settings={'epochs':1});m=a['model']
        np.testing.assert_allclose(m.predict(x[40:],p[40:]+100),a['prediction']+100,atol=1e-12,rtol=0)
        tmp=ROOT/'.test_temp';tmp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as d:
            path=Path(d)/'model.pt';m.save(path);loaded=model.SparseEvidence.load(path)
            np.testing.assert_array_equal(loaded.predict(x[40:],p[40:]),a['prediction'])
        self.assertFalse(m.models[0].coef_.shape==(0,))
    def test_refit_rebuilds_posterior_and_rejects_outer_labels(self):
        x,y,p=self.data();c=dict(max_iter=25)
        a=model.fit_predict(c,x[:35],y[:35],None,x[35:40],None,NAMES,81,selection_y=y[35:40])
        b=model.fit_predict(c,x[:40],y[:40],None,x[40:],None,NAMES,81,selected_settings=a['selected_settings'])
        self.assertFalse(np.array_equal(a['model'].center,b['model'].center))
        with self.assertRaisesRegex(ValueError,'never both'):
            model.fit_predict(c,x[:40],y[:40],None,x[40:],None,NAMES,81,selection_y=y[40:],selected_settings=a['selected_settings'])

if __name__=='__main__':unittest.main()
