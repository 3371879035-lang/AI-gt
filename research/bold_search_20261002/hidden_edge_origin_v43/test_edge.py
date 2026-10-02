import copy, pickle, unittest
import numpy as np
import torch
from model import create
from edge_primitives import checks
from tiny_fixture import tiny_checkpoint


class EdgeChecks(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(43)
        self.x=rng.normal(size=(40,25));self.x[:,21]=np.tile([1.,2.],20)
        self.x[:,22:24]=[500.,120.];self.x[:,24]=120.
        self.y=self.x[:,22:24].copy();self.y[:,1]+=1.+.2*self.x[:,0]
        self.q=self.x[:5].copy();self.q[:,0]+=.12
        self.cap=dict(experts=[tiny_checkpoint(s) for s in range(7)],parent_identity='tiny-only',
            audit_binding=dict(query_truth_present=False))

    def model(self,mode='cubic'):
        m=create(dict(kind='continue',edge_mode=mode,max_steps=4));m.bind_capsule(self.cap);return m

    def test_twelve_numeric_prerequisites(self):self.assertEqual(len(checks()),12)

    def test_all_modes_complete_initial_function(self):
        for mode in ('piecewise','cubic','shared'):
            m=self.model(mode);h=m.fit(self.x,self.y,fixed=0,seed=11)
            np.testing.assert_array_equal(m.predict(self.q),self.q[:,22:24])
            self.assertEqual(h['curves'][0]['mean_expert_delta_RMS'],0.)
            self.assertEqual(h['curves'][0]['adaptation']['coefficient_RMS'],0.)

    def test_actual_coefficients_functions_and_fit_projection(self):
        for mode in ('piecewise','cubic','shared'):
            m=self.model(mode);h=m.fit(self.x,self.y,fixed=4,seed=11)
            self.assertGreater(h['curves'][-1]['mean_expert_delta_RMS'],0.)
            self.assertTrue(all(e['original_base_gradients_absent'] and e['coefficient_gradient_norm']>0. for e in h['stages']))
            self.assertLess(m.statistics()['FIT_float64_constant_linear_projection_residual'],1e-8)
            self.assertLess(m.statistics()['FIT_float32_forward_projection_residual'],1e-5)

    def test_budget_and_shared_control_subspace(self):
        models=[]
        for mode in ('piecewise','cubic','shared'):
            m=self.model(mode);h=m.fit(self.x,self.y,fixed=2,seed=11);models.append(m)
            self.assertEqual(len(h['stages']),2)
        self.assertEqual(models[0].statistics()['trainable_parameters'],models[1].statistics()['trainable_parameters'])
        self.assertEqual(models[1].statistics()['trainable_parameters'],models[2].statistics()['trainable_parameters']*models[1].models[0].width)
        a=models[1].models[0];b=models[2].models[0]
        # Shared functions are the explicit W0-transported subspace of edge functions.
        w=b.par('backbone.weights.0').detach()
        with torch.no_grad():a.coefficients.copy_(b.coefficients[:,:,None,:]*w[:,:,:,None])
        z=a.hidden_input(a.encode(self.q[:,:22]))
        torch.testing.assert_close(a.edge_correction(z),b.edge_correction(z),rtol=1e-5,atol=1e-7)

    def test_original_references_statistics_and_iron_frozen(self):
        m=self.model();m.fit(self.x,self.y,fixed=4,seed=11)
        for learned,reference,cap in zip(m.models,m.references,self.cap['experts']):
            for key,value in cap['state_dict'].items():
                for net in (learned,reference):
                    actual=net.log_center if key=='log_center' else net.params[key.replace('.','__')]
                    self.assertTrue(torch.equal(actual.detach(),value))
            np.testing.assert_array_equal(learned.center,cap['center']);np.testing.assert_array_equal(learned.scale,cap['scale'])
        np.testing.assert_array_equal(m.predict(self.q)[:,0],self.q[:,22])

    def test_save_load_query_group_and_map_immutability(self):
        m=self.model();m.fit(self.x,self.y,fixed=4,seed=11)
        before=[copy.deepcopy(net.coords) for net in m.models]
        tensors={k:v.clone() for k,v in m.models.state_dict().items()}
        pred=m.predict(self.q);saved=pickle.loads(pickle.dumps(m))
        np.testing.assert_array_equal(pred,saved.predict(self.q))
        np.testing.assert_allclose(pred,np.concatenate([m.predict(self.q[:2]),m.predict(self.q[2:])]),rtol=1e-7,atol=1e-5)
        m.predict(self.x)
        for net,old in zip(m.models,before):
            for key in ('lo','span','constant','projection'):self.assertTrue(torch.equal(getattr(net.coords,key),getattr(old,key)))
        self.assertTrue(all(torch.equal(v,m.models.state_dict()[k]) for k,v in tensors.items()))

    def test_fixed_query_labels_physically_unused(self):
        class Poison:
            def __iter__(self):raise AssertionError('Query truth read')
        a=self.model();b=self.model()
        ha=a.fit(self.x,self.y,fixed=2,seed=11,selection=Poison())
        hb=b.fit(self.x,self.y,fixed=2,seed=11)
        self.assertEqual(ha,hb);np.testing.assert_array_equal(a.predict(self.q),b.predict(self.q))

    def test_selection_does_not_change_fit_learning(self):
        a=self.model();b=self.model()
        ha=a.fit(self.x,self.y,selection=(self.q,self.y[:5]),seed=11)
        hb=b.fit(self.x,self.y,selection=(self.q,self.y[:5]*1.1),seed=11)
        self.assertEqual(ha['stages'],hb['stages'])
        for ra,rb in zip(ha['curves'],hb['curves']):
            self.assertEqual(ra['training'],rb['training']);self.assertEqual(ra['adaptation'],rb['adaptation'])


if __name__=='__main__':unittest.main()
