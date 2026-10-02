import copy,pickle,unittest
import numpy as np
import torch
from model import create
from risk_primitives import numerical_checks
from factor_model import create as factor_create
from edge_model import create as edge_create
from tiny_fixture import tiny_checkpoint

class RiskChecks(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(44)
        self.x=rng.normal(size=(40,25));self.x[:,21]=np.tile([1.,2.],20)
        self.x[:,22:24]=[500.,120.];self.x[:,24]=120.
        self.y=self.x[:,22:24].copy();self.y[:,1]+=1.+.2*self.x[:,0]
        self.q=self.x[:5].copy();self.q[:,0]+=.12
        self.cap=dict(experts=[tiny_checkpoint(s) for s in range(7)],parent_identity='tiny-only',
            audit_binding=dict(query_truth_present=False))

    def model(self,mode='cubic',weight=1):
        m=create(dict(kind='continue',parameter_class=mode,risk_weight=weight,max_steps=4))
        m.bind_capsule(self.cap);return m

    def test_eight_numeric_prerequisites(self):self.assertEqual(numerical_checks()['numerical_checks'],8)

    def test_complete_initial_function_and_input_derivative(self):
        for mode in ('affine','cubic','shared'):
            m=self.model(mode);h=m.fit(self.x,self.y,fixed=0,seed=11)
            np.testing.assert_array_equal(m.predict(self.q),self.q[:,22:24])
            self.assertLessEqual(h['curves'][0]['FIT_correction_Jacobian']['mean_half_squared_norm'],1e-14)

    def test_zero_weight_actual_ordinary_path_exact(self):
        for mode in ('affine','cubic','shared'):
            a=self.model(mode,0)
            b=factor_create(dict(kind='continue',update_mode='full_delta',max_steps=4)) if mode=='affine' else edge_create(dict(kind='continue',edge_mode=mode,max_steps=4))
            b.bind_capsule(self.cap)
            self.assertEqual(a.fit(self.x,self.y,fixed=2,seed=11),b.fit(self.x,self.y,fixed=2,seed=11))
            np.testing.assert_array_equal(a.predict(self.q),b.predict(self.q))

    def test_differentiable_encoding_preserves_actual_values(self):
        for mode in ('affine','cubic','shared'):
            m=self.model(mode);m.fit(self.x,self.y,fixed=0,seed=11)
            z,encoded=m.input_graph(self.x[:,:22])
            for net,actual in zip(m.models,encoded):
                self.assertTrue(torch.equal(actual.detach(),net.encode(self.x[:,:22])))
            self.assertEqual(z.shape,(len(self.x),21));self.assertTrue(z.requires_grad)

    def test_real_double_backward_and_function_movement(self):
        for mode in ('affine','cubic','shared'):
            m=self.model(mode);h=m.fit(self.x,self.y,fixed=4,seed=11)
            self.assertGreater(h['curves'][-1]['mean_expert_delta_RMS'],0.)
            self.assertGreater(h['curves'][-1]['FIT_correction_Jacobian']['RMS'],0.)
            self.assertTrue(all(e['original_base_gradients_absent'] and e['reference_input_derivative_preserved'] for e in h['stages']))
            for net in m.models:net.zero_grad()
            e,j=m.penalty(self.x[:,:22]);e.backward()
            energy=sum(float(p.grad.square().sum()) for p in m.models.parameters() if p.requires_grad and p.grad is not None)
            self.assertGreater(energy,0.)
            self.assertTrue(all(p.grad is None for net in m.references for p in net.parameters()))

    def test_scalar_input_derivative_matches_finite_difference(self):
        m=self.model('affine');m.fit(self.x,self.y,fixed=4,seed=11)
        raw=self.x[:8,:22].copy();_,jac=m.penalty(raw)
        for field in (0,1):
            eps=.02;upper=raw.copy();lower=raw.copy()
            upper[:,field]+=eps*float(m.FIT_scale[field]);lower[:,field]-=eps*float(m.FIT_scale[field])
            with torch.no_grad():
                def correction(points):
                    d=m._delta([net.encode(points) for net in m.models])
                    return (.25*d[:,6]-.25*d[:,0]+.5*d[:,:6].mean(1)).numpy()/m.unit
                numeric=(correction(upper)-correction(lower))/(2*eps)
            np.testing.assert_allclose(jac[:,field].detach().numpy(),numeric,rtol=.03,atol=2e-5)

    def test_original_reference_and_iron_unchanged(self):
        m=self.model();m.fit(self.x,self.y,fixed=4,seed=11)
        for learned,reference,cap in zip(m.models,m.references,self.cap['experts']):
            for key,value in cap['state_dict'].items():
                for net in (learned,reference):
                    actual=net.log_center if key=='log_center' else net.params[key.replace('.','__')]
                    self.assertTrue(torch.equal(actual.detach(),value))
        np.testing.assert_array_equal(m.predict(self.q)[:,0],self.q[:,22])

    def test_query_statistics_maps_parameters_save_and_group(self):
        m=self.model();m.fit(self.x,self.y,fixed=4,seed=11)
        before=copy.deepcopy(m.models.state_dict());center=m.FIT_center.clone();scale=m.FIT_scale.clone()
        maps=[copy.deepcopy(n.coords) for n in m.models]
        pred=m.predict(self.q);saved=pickle.loads(pickle.dumps(m))
        np.testing.assert_array_equal(pred,saved.predict(self.q))
        np.testing.assert_allclose(pred,np.concatenate([m.predict(self.q[:2]),m.predict(self.q[2:])]),rtol=1e-7,atol=1e-5)
        self.assertTrue(torch.equal(center,m.FIT_center) and torch.equal(scale,m.FIT_scale))
        self.assertTrue(all(torch.equal(v,m.models.state_dict()[k]) for k,v in before.items()))
        for net,old in zip(m.models,maps):
            self.assertTrue(all(torch.equal(getattr(net.coords,k),getattr(old,k)) for k in ('lo','span','constant','projection')))

    def test_fixed_query_truth_physically_unused(self):
        class Poison:
            def __iter__(self):raise AssertionError('Query truth read')
        a=self.model();b=self.model()
        self.assertEqual(a.fit(self.x,self.y,fixed=2,seed=11,selection=Poison()),b.fit(self.x,self.y,fixed=2,seed=11))

    def test_selection_labels_do_not_change_learning_or_FIT_statistics(self):
        a=self.model();b=self.model()
        ha=a.fit(self.x,self.y,selection=(self.q,self.y[:5]),seed=11)
        hb=b.fit(self.x,self.y,selection=(self.q,self.y[:5]*1.1),seed=11)
        self.assertEqual(ha['stages'],hb['stages'])
        for ca,cb in zip(ha['curves'],hb['curves']):
            self.assertEqual(ca['training'],cb['training']);self.assertEqual(ca['FIT_correction_Jacobian'],cb['FIT_correction_Jacobian'])

if __name__=='__main__':unittest.main()
