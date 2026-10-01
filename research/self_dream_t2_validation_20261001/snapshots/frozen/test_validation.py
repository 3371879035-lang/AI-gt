import unittest
import numpy as np
from residual import fit
from validation_worker import refit
class Tests(unittest.TestCase):
    def test_frozen_refit_matches_selected_training(self):
        r=np.random.default_rng(90);x=r.normal(size=(60,4));p=100+2*x[:,0];y=p+np.sin(x[:,1]);parts=p[:,None]+r.normal(size=(60,8));ids=np.arange(60)
        a=[x[:40],y[:40],p[:40],parts[:40],ids[:40]];q=[x[40:],y[40:],p[40:],parts[40:],ids[40:]]
        for g in [{'family':'attention','input':'expert_contrast','head':'residual','pc':True},
                  {'family':'product','input':'expert_contrast','head':'sign_magnitude','pc':True},
                  {'family':'kernel','input':'expert_contrast','head':'residual','pc':False}]:
            selected,t=fit(g,a,q,90,max_steps=5)
            rebuilt=refit(g,a,90,t['selected_steps'],t['mix'])
            np.testing.assert_array_equal(selected.predict(q[0],q[2],q[3],q[4]),rebuilt.predict(q[0],q[2],q[3],q[4]))
    def test_refit_cannot_accept_query_targets(self):
        with self.assertRaises(TypeError):refit({},[],0,0,0.,query_y=[1])
if __name__=='__main__':unittest.main()
