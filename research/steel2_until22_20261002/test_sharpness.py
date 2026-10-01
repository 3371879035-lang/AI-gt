import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from sharpness import sharpness_step
import field_sharpness as field
import warm_sharpness as warm
import test_member_objective as fixtures

NAMES=['x'+str(i) for i in range(21)]+['spout_no']
ROOT=Path(__file__).resolve().parent

class SharpnessContracts(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_scalar_two_pass_gradient_updates_restored_base(self):
        w=torch.nn.Parameter(torch.tensor(1.));opt=torch.optim.SGD([w],lr=.1)
        trace=sharpness_step([w],opt,lambda:.5*w.square(),.1)
        self.assertAlmostEqual(float(w.detach()),.89,places=6)
        self.assertGreater(trace['sharp_loss'],trace['base_loss'])
    def test_restore_even_on_second_closure_error(self):
        w=torch.nn.Parameter(torch.tensor(1.));opt=torch.optim.SGD([w],lr=.1);calls=[]
        def closure():
            calls.append(1)
            if len(calls)==2:raise RuntimeError('Injected second-pass fault')
            return w.square()
        with self.assertRaisesRegex(RuntimeError,'second-pass'):sharpness_step([w],opt,closure,.1)
        self.assertEqual(float(w.detach()),1.)
    def test_radius_zero_exact_adam_control_and_frozen_parameters(self):
        a=torch.nn.Parameter(torch.tensor(1.));b=torch.nn.Parameter(torch.tensor(1.));frozen=torch.nn.Parameter(torch.tensor(4.),requires_grad=False)
        oa=torch.optim.AdamW([a],lr=.01);ob=torch.optim.AdamW([b],lr=.01)
        sharpness_step([a,frozen],oa,lambda:(a-frozen).square(),0)
        ob.zero_grad();(b-frozen).square().backward();ob.step()
        torch.testing.assert_close(a,b,rtol=0,atol=0);self.assertEqual(float(frozen),4.)
    def test_cold_roundtrip_and_fit_independent_of_query_population(self):
        rng=np.random.default_rng(71);x=rng.normal(size=(24,22));x[:,-1]=rng.integers(1,4,24);y=np.c_[500+20*x[:,0],125+6*x[:,1]]
        c=dict(width=8,layers=1,dropout=0.,optimizer='sam',target_mode='direct')
        a=field.fit_predict(c,x[:16],y[:16],None,x[16:],None,NAMES,71,selected_settings={'epochs':2})
        b=field.fit_predict(c,x[:16],y[:16],None,x[16:]*999,None,NAMES,71,selected_settings={'epochs':2})
        for k in a['model'].net.state_dict():torch.testing.assert_close(a['model'].net.state_dict()[k],b['model'].net.state_dict()[k],rtol=0,atol=0)
        tmp=ROOT/'.test_temp';tmp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as d:
            path=Path(d)/'model.pt';a['model'].save(path);m=field.DistributionModel.load(path)
            np.testing.assert_array_equal(m.predict(x[16:]),a['prediction'])
    def test_warm_scope_zero_epoch_and_roundtrip(self):
        # Fixture makes seven tiny fit-bound local experts, no deployment model.
        fixture=fixtures.JointTests(methodName='test_initial_identity_and_composition');fixture.setUp()
        try:
            c={**fixture.config,'sharp_radius':.05}
            settings=dict(epochs=0,freeze_bodies=False,experts=7,objective='pooled',optimizer='sam',sharp_radius=.05)
            a=warm.fit_predict(c,fixture.x,fixture.y,fixture.parent,fixture.qx,fixture.qparent,['a','b'],17,selected_settings=settings)
            np.testing.assert_array_equal(a['prediction'],fixture.qparent)
            settings['epochs']=2
            b=warm.fit_predict(c,fixture.x,fixture.y,fixture.parent,fixture.qx,fixture.qparent,['a','b'],17,selected_settings=settings)
            self.assertTrue(any(not torch.equal(p,q) for expert,anchor in zip(b['model'].network.experts,b['model'].anchor_network.experts) for p,q in zip(expert.backbone.parameters(),anchor.backbone.parameters())))
            path=fixture.root/'sharp.joblib';b['model'].save(path);loaded=warm.JointExperts.load(path)
            np.testing.assert_array_equal(loaded.predict(fixture.qx,fixture.qparent),b['prediction'])
            bad={**c,'query_idx':[10,20]}
            with self.assertRaisesRegex(ValueError,'overlaps'):warm.fit_predict(bad,fixture.x,fixture.y,fixture.parent,fixture.qx,fixture.qparent,['a','b'],17,selected_settings=settings)
        finally:fixture.tearDown()
    def test_warm_zero_epoch_is_selectable_and_outer_labels_rejected(self):
        fixture=fixtures.JointTests(methodName='test_initial_identity_and_composition');fixture.setUp()
        try:
            c={**fixture.config,'sharp_radius':.05}
            a=warm.fit_predict(c,fixture.x,fixture.y,fixture.parent,fixture.qx,fixture.qparent,['a','b'],17,selection_y=fixture.qparent)
            self.assertEqual(a['selected_settings']['epochs'],0)
            np.testing.assert_array_equal(a['prediction'],fixture.qparent)
            with self.assertRaisesRegex(ValueError,'OR fixed'):
                warm.fit_predict(c,fixture.x,fixture.y,fixture.parent,fixture.qx,fixture.qparent,['a','b'],17,selection_y=fixture.qparent,selected_settings=a['selected_settings'])
        finally:fixture.tearDown()

if __name__=='__main__':unittest.main()
