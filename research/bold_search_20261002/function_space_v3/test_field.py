import pickle
import unittest
import numpy as np
import torch
from field_model import create,suggested_configs


class StructuredChecks(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(9);self.x=rng.normal(size=(30,22));self.sx=rng.normal(size=(7,22))
        self.y=np.c_[300*np.exp(.07*self.x[:,0]+.03*self.x[:,1]*self.x[:,2]),120*np.exp(.05*self.x[:,3])]
        self.sy=np.c_[300*np.exp(.07*self.sx[:,0]),120*np.exp(.05*self.sx[:,3])]
        self.cfg=dict(kind='sparse_pair',graph='target',width=8,max_steps=2)

    def test_fixed_ignores_selection(self):
        a,b=create(self.cfg),create(self.cfg)
        a.fit(self.x,self.y,(self.sx,self.sy),fixed=2,seed=1)
        b.fit(self.x,self.y,(self.sx*100,self.sy*100),fixed=2,seed=1)
        np.testing.assert_array_equal(a.predict(self.sx),b.predict(self.sx))

    def test_fit_representation_and_training_do_not_read_queries(self):
        a,b=create(self.cfg),create(self.cfg)
        ra=a.fit(self.x,self.y,(self.sx,self.sy),seed=1)
        rb=b.fit(self.x,self.y,(self.sx*100,self.sy*100),seed=1)
        self.assertEqual([r['training'] for r in ra['curves']],[r['training'] for r in rb['curves']])
        for name in ('knots','bandwidth','coef','pairs','pair_mask'):
            np.testing.assert_array_equal(getattr(a.rep,name),getattr(b.rep,name))

    def test_pair_module_uses_exactly_two_tokens(self):
        a=create(self.cfg);a.fit(self.x,self.y,fixed=0,seed=1)
        tokens=torch.randn(6,2,8)
        seen=[]
        handle=a.net.attention.register_forward_pre_hook(lambda m,args:seen.append(args[0].shape[1]))
        a.net._interact(tokens);handle.remove()
        self.assertEqual(seen,[2])
        self.assertTrue((a.rep.pairs[:,0]!=a.rep.pairs[:,1]).all())

    def test_serialization_and_positive_configs(self):
        for cfg in suggested_configs():
            a=create(dict(cfg,width=8));r=a.fit(self.x,self.y,fixed=1,seed=1)
            self.assertEqual(r['steps'],1)
            p=a.predict(self.sx);b=pickle.loads(pickle.dumps(a))
            self.assertTrue(np.isfinite(p).all() and (p>0).all())
            np.testing.assert_array_equal(p,b.predict(self.sx))

    def test_pair_graph_is_actual_fit_only(self):
        a=create(self.cfg);r=a.fit(self.x,self.y,fixed=0,seed=1)
        self.assertEqual(len(r['fit_pairs']),len(r['pair_target_mask']))
        self.assertLessEqual(len(r['fit_pairs']),12)
        self.assertTrue(np.isfinite(a.rep.coef).all())


if __name__=='__main__':unittest.main()
