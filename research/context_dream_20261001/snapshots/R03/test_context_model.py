"""Small artificial arrays test isolation/math only, not production training data."""
import unittest,tempfile
from pathlib import Path
import numpy as np,torch
from context_model import Model,assert_disjoint,fit

class Isolation(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(1);self.x=rng.normal(size=(40,5));self.y=100+self.x[:,0]*4
        self.ids=np.arange(40);self.cfg={'family':'retrieval','width':16,'context_size':8,'max_steps':5}
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):assert_disjoint([1,2],[2,3])
    def test_prediction_overlap_rejected(self):
        m=Model(self.cfg,self.x,self.y,self.ids,1)
        with self.assertRaises(ValueError):m.predict(self.x[:1],self.ids[:1])
    def test_self_label_excluded(self):
        for family in ['retrieval','global']:
            cfg={**self.cfg,'family':family};m=Model(cfg,self.x,self.y,self.ids,1)
            q=m.bank_x[:10];idx=torch.arange(10)
            for training in [False,True]:
                ix=m.references(q,idx,training,torch.Generator().manual_seed(2))
                self.assertFalse(bool(torch.any(ix==idx[:,None])))
    def test_row_order_invariant(self):
        m=Model(self.cfg,self.x,self.y,self.ids,1);q=self.x[:5]+.02
        p=m.predict(q,np.arange(100,105));pr=m.predict(q[::-1].copy(),np.arange(100,105)[::-1])
        np.testing.assert_allclose(p,pr[::-1],rtol=0,atol=1e-5)
    def test_reference_labels_affect_output(self):
        m=Model(self.cfg,self.x,self.y,self.ids,1);q=self.x[:5]+.02
        p=m.predict(q);alt=m.predict(q,reference_label_override=m.bank_y.numpy()+1.)
        self.assertGreater(float(np.max(abs(p-alt))),.01)
    def test_saved_model_exact(self):
        m=Model(self.cfg,self.x,self.y,self.ids,1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'weights.pt';m.save(p);loaded=Model.load(p)
            np.testing.assert_array_equal(m.predict(self.x[:5]+.02),loaded.predict(self.x[:5]+.02))
    def test_only_inner_labels_select_steps(self):
        model,meta=fit(self.cfg,self.x[:30],self.y[:30],self.ids[:30],1,selection=(self.x[30:],self.y[30:],self.ids[30:]))
        self.assertLessEqual(meta['steps'],5);self.assertFalse(meta['external_pretrained_weights'])
    def test_conditional_solver_save_and_label_effect(self):
        for family in ['bayes_global','bayes_retrieval']:
            cfg={**self.cfg,'family':family,'context_size':32,'log_target':True}
            m=Model(cfg,self.x,self.y,self.ids,2);q=self.x[:5]+.02
            p=m.predict(q,np.arange(100,105))
            changed=m.predict(q,np.arange(100,105),reference_label_override=m.bank_y.numpy()+1.)
            self.assertGreater(float(np.max(abs(changed-p))),.01)
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'model.pt';m.save(path)
                np.testing.assert_array_equal(p,Model.load(path).predict(q,np.arange(100,105)))
    def test_conditional_solver_gradient_is_finite(self):
        cfg={**self.cfg,'family':'bayes_global','context_size':32,'log_target':True}
        m=Model(cfg,self.x,self.y,self.ids,2);qi=torch.arange(5)
        ix=m.references(m.bank_x[qi],qi,True,torch.Generator().manual_seed(1))
        loss=(m.net(m.bank_x[qi],m.bank_x[ix],m.bank_y[ix])-m.bank_y[qi]).square().mean();loss.backward()
        self.assertTrue(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in m.net.parameters()))
    def test_spline_knots_fit_side_only_and_save(self):
        cfg={**self.cfg,'family':'spline_global','context_size':1000,'log_target':True}
        m=Model(cfg,self.x,self.y,self.ids,2)
        expected=torch.quantile(m.bank_x,torch.tensor([.1,.3,.5,.7,.9]),dim=0).T
        torch.testing.assert_close(m.net.knots,expected)
        old=m.net.knots.clone();q=self.x[:5]+10.
        output=m.predict(q,np.arange(100,105));torch.testing.assert_close(old,m.net.knots)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';m.save(path)
            np.testing.assert_array_equal(output,Model.load(path).predict(q,np.arange(100,105)))

if __name__=='__main__':unittest.main()
