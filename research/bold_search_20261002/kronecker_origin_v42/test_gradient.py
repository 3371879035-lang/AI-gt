import copy,pickle,unittest
import numpy as np
import torch
from gradient_model import create
from matrix_primitives import numerical_checks
from tiny_fixture import tiny_checkpoint
from factor_model import create as factor_create

class GradientChecks(unittest.TestCase):
    def setUp(self):
        g=np.random.default_rng(42);self.x=g.normal(size=(40,25))
        self.x[:,21]=np.tile([1.,2.],20);self.x[:,22:24]=[500,120];self.x[:,24]=120
        self.y=self.x[:,22:24].copy();self.y[:,1]+=1+.2*self.x[:,0]
        self.q=self.x[:5].copy();self.q[:,0]+=.12
        self.cap=dict(experts=[tiny_checkpoint(s) for s in range(7)],parent_identity='tiny-only',
            audit_binding=dict(query_truth_present=False))
    def model(self,mode='grafted'):
        m=create(dict(kind='continue',optimizer_mode=mode,max_steps=4));m.bind_capsule(self.cap);return m
    def states_equal(self,a,b):
        self.assertEqual(len(a),len(b))
        for x,y in zip(a,b):
            for key in x:
                if torch.is_tensor(x[key]):self.assertTrue(torch.equal(x[key],y[key]))
                else:self.assertEqual(x[key],y[key])
    def test_eight_numerical_prerequisites(self):self.assertTrue(numerical_checks()['passed'])
    def test_same_complete_initial_function(self):
        for mode in ('diagonal','matrix','grafted'):
            m=self.model(mode);h=m.fit(self.x,self.y,fixed=0,seed=11)
            np.testing.assert_array_equal(m.predict(self.q),self.q[:,22:24])
            self.assertEqual(h['curves'][0]['adaptation']['gradient_metric']['metric_steps'],0)
    def test_actual_metric_function_and_direction_movement(self):
        for mode in ('diagonal','matrix','grafted'):
            m=self.model(mode);h=m.fit(self.x,self.y,fixed=4,seed=11)
            self.assertGreater(h['curves'][-1]['mean_expert_delta_RMS'],0)
            stats=h['curves'][-1]['adaptation']['gradient_metric']
            self.assertEqual(stats['metric_steps'],4);self.assertGreater(stats['mean_offdiagonal_second_moment_fraction'],0)
            self.assertLess(stats['spectral_root_max_residual'],1e-5)
            self.assertTrue(all(e['original_base_gradients_absent'] for e in h['stages']))
            if mode=='grafted':self.assertLess(max(e['matrix_update']['max_graft_norm_relative_error'] for e in h['stages']),1e-5)
    def test_equal_parameter_class_and_initial_matrices(self):
        a=self.model('grafted');b=self.model('diagonal')
        a.fit(self.x,self.y,fixed=0,seed=11);b.fit(self.x,self.y,fixed=0,seed=11)
        self.assertEqual(a.statistics()['trainable_parameters'],b.statistics()['trainable_parameters'])
        for key,value in a.models.state_dict().items():self.assertTrue(torch.equal(value,b.models.state_dict()[key]))
    def test_all_originals_references_and_normalization_frozen(self):
        m=self.model();m.fit(self.x,self.y,fixed=4,seed=11)
        for learned,ref,cap in zip(m.models,m.references,self.cap['experts']):
            for key,tensor in cap['state_dict'].items():
                for network in (learned,ref):
                    value=network.log_center if key=='log_center' else network.params[key.replace('.','__')]
                    self.assertTrue(torch.equal(value.detach(),tensor))
                if key.startswith('backbone.weights.'):
                    self.assertTrue(torch.equal(learned.updates[key.rsplit('.',1)[-1]].base,tensor))
            np.testing.assert_array_equal(learned.center,cap['center']);np.testing.assert_array_equal(learned.scale,cap['scale'])
    def test_old_iron_save_load_and_metric_roundtrip(self):
        m=self.model();m.fit(self.x,self.y,fixed=4,seed=11);pred=m.predict(self.q)
        np.testing.assert_array_equal(pred[:,0],self.q[:,22]);saved=pickle.loads(pickle.dumps(m))
        np.testing.assert_array_equal(pred,saved.predict(self.q))
        self.states_equal(m.matrix_optimizer.state_dict(),saved.matrix_optimizer.state_dict())
        np.testing.assert_allclose(pred,np.concatenate([m.predict(self.q[:2]),m.predict(self.q[2:])]),rtol=1e-7,atol=1e-5)
    def test_fixed_ignores_query_truth(self):
        class Poison:
            def __iter__(self):raise AssertionError('Query truth read')
        a=self.model();b=self.model()
        a.fit(self.x,self.y,fixed=2,seed=11,selection=Poison());b.fit(self.x,self.y,fixed=2,seed=11)
        np.testing.assert_array_equal(a.predict(self.q),b.predict(self.q));self.states_equal(a.matrix_optimizer.state_dict(),b.matrix_optimizer.state_dict())
    def test_selection_does_not_change_FIT_metric_exposure(self):
        a=self.model();b=self.model()
        ah=a.fit(self.x,self.y,selection=(self.q,self.y[:5]),seed=11)
        bh=b.fit(self.x,self.y,selection=(self.q,self.y[:5]*1.1),seed=11)
        self.assertEqual(ah['stages'],bh['stages'])
        for ar,br in zip(ah['curves'],bh['curves']):
            self.assertEqual(ar['training'],br['training']);self.assertEqual(ar['adaptation'],br['adaptation'])
        self.assertEqual(a.matrix_optimizer.metrics[0].steps,a.chosen_steps)
        self.assertEqual(b.matrix_optimizer.metrics[0].steps,b.chosen_steps)
    def test_actual_old_AdamW_control_is_unchanged(self):
        m=factor_create(dict(kind='continue',update_mode='full_delta',max_steps=4));m.bind_capsule(self.cap)
        h=m.fit(self.x,self.y,fixed=2,seed=11)
        self.assertNotIn('gradient_metric',h['curves'][0]['adaptation']);self.assertFalse(hasattr(m,'matrix_optimizer'))
    def test_inference_never_updates_metric_or_parameter_state(self):
        m=self.model();m.fit(self.x,self.y,fixed=2,seed=11)
        before=copy.deepcopy(m.matrix_optimizer.state_dict());parameters={k:v.clone() for k,v in m.models.state_dict().items()}
        m.predict(self.q);m.predict(self.x)
        self.states_equal(before,m.matrix_optimizer.state_dict())
        self.assertTrue(all(torch.equal(v,m.models.state_dict()[k]) for k,v in parameters.items()))

if __name__=='__main__':unittest.main()

