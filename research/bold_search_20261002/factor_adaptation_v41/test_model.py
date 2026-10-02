import pickle,unittest
import numpy as np
import torch
from model import create
from primitives import checks
from tiny_fixture import tiny_checkpoint
from warm_model import WarmT2

class FactorChecks(unittest.TestCase):
    def setUp(self):
        g=np.random.default_rng(41);self.x=g.normal(size=(40,25))
        self.x[:,21]=np.tile([1.,2.],20);self.x[:,22:24]=[500,120];self.x[:,24]=120
        self.y=self.x[:,22:24].copy();self.y[:,1]+=1+.2*self.x[:,0]
        self.q=self.x[:5].copy();self.q[:,0]+=.12
        self.cap=dict(experts=[tiny_checkpoint(s) for s in range(7)],parent_identity='tiny-only',
            audit_binding=dict(query_truth_present=False))
    def model(self,mode='learned_factor'):
        m=create(dict(kind='continue',update_mode=mode,max_steps=4));m.bind_capsule(self.cap);return m
    def test_eight_numerical_prerequisites(self):self.assertTrue(checks()['passed'])
    def test_initial_complete_function(self):
        for mode in ('learned_factor','fixed_factor','full_delta'):
            m=self.model(mode);h=m.fit(self.x,self.y,fixed=0,seed=11)
            np.testing.assert_array_equal(m.predict(self.q),self.q[:,22:24])
            self.assertEqual(h['curves'][0]['adaptation']['matrix_delta_RMS'],0)
    def test_actual_gradients_and_rank_motion(self):
        for mode in ('learned_factor','fixed_factor','full_delta'):
            m=self.model(mode);h=m.fit(self.x,self.y,fixed=4,seed=11)
            self.assertGreater(h['curves'][-1]['mean_expert_delta_RMS'],0)
            self.assertTrue(all(e['original_base_gradients_absent'] for e in h['stages']))
            if mode!='full_delta':
                self.assertEqual(h['stages'][0]['A_gradient_norm'],0)
                self.assertGreater(h['stages'][0]['B_gradient_norm'],0)
                self.assertLessEqual(h['curves'][-1]['adaptation']['maximum_actual_delta_rank'],2)
                if mode=='learned_factor':self.assertGreater(h['stages'][-1]['A_gradient_norm'],0)
    def test_same_initial_factors_and_fixed_A(self):
        a=self.model('learned_factor');b=self.model('fixed_factor')
        a.fit(self.x,self.y,fixed=0,seed=11);b.fit(self.x,self.y,fixed=0,seed=11)
        for am,bm in zip(a.models,b.models):
            for au,bu in zip(am.updates.values(),bm.updates.values()):self.assertTrue(torch.equal(au.A,bu.A))
        h=b.fit(self.x,self.y,fixed=4,seed=11)
        self.assertEqual(h['curves'][-1]['adaptation']['A_displacement_RMS'],0)
    def test_all_original_weights_reference_and_normalization_frozen(self):
        m=self.model();m.fit(self.x,self.y,fixed=4,seed=11)
        for learned,ref,cap in zip(m.models,m.references,self.cap['experts']):
            for key,tensor in cap['state_dict'].items():
                for network in (learned,ref):
                    value=network.log_center if key=='log_center' else network.params[key.replace('.','__')]
                    self.assertTrue(torch.equal(value.detach(),tensor))
                if key.startswith('backbone.weights.'):
                    self.assertTrue(torch.equal(learned.updates[key.rsplit('.',1)[-1]].base,tensor))
            np.testing.assert_array_equal(learned.center,cap['center']);np.testing.assert_array_equal(learned.scale,cap['scale'])
    def test_old_iron_save_load_query_groups(self):
        m=self.model();m.fit(self.x,self.y,fixed=4,seed=11);pred=m.predict(self.q)
        np.testing.assert_array_equal(pred[:,0],self.q[:,22])
        np.testing.assert_array_equal(pred,pickle.loads(pickle.dumps(m)).predict(self.q))
        np.testing.assert_allclose(pred,np.concatenate([m.predict(self.q[:2]),m.predict(self.q[2:])]),rtol=1e-7,atol=1e-5)
    def test_fixed_ignores_query_truth(self):
        class Poison:
            def __iter__(self):raise AssertionError('Query truth read')
        a=self.model();b=self.model()
        a.fit(self.x,self.y,fixed=2,seed=11,selection=Poison());b.fit(self.x,self.y,fixed=2,seed=11)
        np.testing.assert_array_equal(a.predict(self.q),b.predict(self.q))
    def test_selection_does_not_change_FIT_optimization(self):
        a=self.model();b=self.model()
        ah=a.fit(self.x,self.y,selection=(self.q,self.y[:5]),seed=11)
        bh=b.fit(self.x,self.y,selection=(self.q,self.y[:5]*1.1),seed=11)
        self.assertEqual(ah['stages'],bh['stages'])
        for ar,br in zip(ah['curves'],bh['curves']):
            self.assertEqual(ar['training'],br['training']);self.assertEqual(ar['adaptation'],br['adaptation'])
    def test_actual_ordinary_does_not_import_adaptation(self):
        m=WarmT2(dict(kind='continue',max_steps=4));m.bind_capsule(self.cap)
        h=m.fit(self.x,self.y,fixed=2,seed=11)
        self.assertNotIn('adaptation',h['curves'][0]);self.assertTrue(all(not hasattr(e,'updates') for e in m.models))
    def test_inference_keeps_private_states_unchanged(self):
        m=self.model();m.fit(self.x,self.y,fixed=2,seed=11)
        before={k:v.clone() for k,v in m.models.state_dict().items()}
        m.predict(self.q);m.predict(self.x)
        self.assertTrue(all(torch.equal(v,m.models.state_dict()[k]) for k,v in before.items()))

if __name__=='__main__':unittest.main()
