import copy,pickle,unittest
import numpy as np
import torch
from group_model import create
from primitives import GroupRiskState,fit_groups
from tiny_fixture import tiny_checkpoint
from warm_model import WarmT2


class GroupChecks(unittest.TestCase):
    def setUp(self):
        g=np.random.default_rng(31);self.x=g.normal(size=(40,25))
        self.x[:,21]=np.tile([1.,2.],20);self.x[:,22:24]=[500,120];self.x[:,24]=120
        self.y=self.x[:,22:24].copy();self.y[:,1]+=1+.4*(self.x[:,21]-1)+.2*self.x[:,0]
        self.q=self.x[:5].copy();self.q[:,0]+=.12
        self.cap=dict(experts=[tiny_checkpoint(s) for s in range(7)],parent_identity='tiny-only',
            audit_binding=dict(query_truth_present=False))
    def model(self,kind='continue',risk='adaptive'):
        m=create(dict(kind=kind,risk=risk,max_steps=4));m.bind_capsule(self.cap);return m
    def test_exponential_ratios_and_simplex(self):
        state=GroupRiskState(3);loss=torch.tensor([1.,3.,2.],dtype=torch.float64,requires_grad=True)
        value,info=state.objective(loss,torch.arange(3))
        expected=torch.softmax(loss.detach(),dim=0)
        torch.testing.assert_close(state.probabilities(),expected,rtol=0,atol=1e-15)
        self.assertAlmostEqual(float(state.probabilities().sum()),1,15)
        self.assertAlmostEqual(float(state.probabilities()[1]/state.probabilities()[0]),np.exp(2),12)
    def test_intended_detached_parameter_gradient(self):
        state=GroupRiskState(2)
        loss=torch.tensor([1.,3.,2.],dtype=torch.float64,requires_grad=True)
        value,info=state.objective(loss,torch.tensor([0,0,1]));value.backward()
        np.testing.assert_allclose(loss.grad.numpy(),[.25,.25,.5],rtol=0,atol=1e-15)
        self.assertFalse(state.log_weights.requires_grad)
    def test_equal_risk_separates_group_counts_from_average(self):
        state=GroupRiskState(2,'equal')
        losses=torch.tensor([1.,3.,8.],dtype=torch.float64,requires_grad=True)
        value,_=state.objective(losses,torch.tensor([0,0,1]));value.backward()
        self.assertEqual(float(value),5.)
        np.testing.assert_allclose(losses.grad.numpy(),[.25,.25,.5])
    def test_absent_group_receives_no_loss_increment(self):
        state=GroupRiskState(3)
        state.objective(torch.tensor([2.],dtype=torch.float64),torch.tensor([0]))
        self.assertEqual(float(state.log_weights[1]-state.log_weights[2]),0.)
        value,_=state.objective(torch.tensor([4.,6.],dtype=torch.float64),torch.tensor([2,2]))
        self.assertEqual(float(value),5.)
    def test_single_group_identity(self):
        losses=torch.tensor([1.,2.,3.],dtype=torch.float64,requires_grad=True)
        for risk in ('equal','adaptive'):
            state=GroupRiskState(1,risk);value,_=state.objective(losses,torch.zeros(3,dtype=torch.int64))
            self.assertEqual(float(value),2.)
    def test_equal_losses_keep_uniform_and_stable_extremes(self):
        state=GroupRiskState(2)
        state.objective(torch.tensor([2.,2.],dtype=torch.float64),torch.tensor([0,1]))
        torch.testing.assert_close(state.probabilities(),torch.tensor([.5,.5],dtype=torch.float64),rtol=0,atol=0)
        state.objective(torch.tensor([1000.,1001.],dtype=torch.float64),torch.tensor([0,1]))
        self.assertTrue(torch.isfinite(state.log_weights).all())
        state.objective(torch.tensor([10000.,0.],dtype=torch.float64),torch.tensor([0,1]))
        value,info=state.objective(torch.tensor([1.],dtype=torch.float64),torch.tensor([1]))
        self.assertEqual(float(value),1.)
        self.assertTrue(np.isfinite(info['probability_entropy']))
    def test_true_spout_assignment_and_unknown_rejected(self):
        values,ids=fit_groups(self.x);np.testing.assert_array_equal(values,[1.,2.])
        np.testing.assert_array_equal(ids.numpy(),np.tile([0,1],20))
        bad=self.x.copy();bad[0,21]=9
        with self.assertRaises(ValueError):fit_groups(bad)
    def test_initial_full_function_and_old_iron_exact(self):
        for kind in ('continue','expand','hidden_block'):
            for risk in ('equal','adaptive'):
                m=self.model(kind,risk);m.fit(self.x,self.y,fixed=0,seed=11)
                np.testing.assert_array_equal(m.predict(self.q),self.q[:,22:24])
                m.fit(self.x,self.y,fixed=2,seed=11)
                np.testing.assert_array_equal(m.predict(self.q)[:,0],self.q[:,22])
    def test_risk_and_parameter_functions_move(self):
        m=self.model('expand');h=m.fit(self.x,self.y,fixed=4,seed=11)
        self.assertGreater(h['curves'][-1]['mean_expert_delta_RMS'],0)
        self.assertGreater(len(h['stages']),0)
        self.assertNotEqual(h['stages'][-1]['probabilities_sha256'],h['stages'][0]['probabilities_sha256'])
    def test_reference_fixed_save_load_and_query_group(self):
        m=self.model('hidden_block');m.fit(self.x,self.y,fixed=2,seed=11)
        for ref,cap in zip(m.references,self.cap['experts']):
            for key,tensor in cap['state_dict'].items():
                value=ref.log_center if key=='log_center' else ref.par(key)
                self.assertTrue(torch.equal(value.detach(),tensor))
        pred=m.predict(self.q)
        np.testing.assert_array_equal(pred,pickle.loads(pickle.dumps(m)).predict(self.q))
        np.testing.assert_allclose(pred,np.concatenate([m.predict(self.q[:2]),m.predict(self.q[2:])]),rtol=1e-7,atol=1e-5)
    def test_fixed_never_accesses_selection(self):
        class Poison:
            def __iter__(self):raise AssertionError('Real query truth accessed')
        a=self.model();b=self.model()
        a.fit(self.x,self.y,fixed=2,seed=11,selection=Poison());b.fit(self.x,self.y,fixed=2,seed=11)
        np.testing.assert_array_equal(a.predict(self.q),b.predict(self.q))
    def test_selection_does_not_change_FIT_training_or_adversary(self):
        a=self.model();b=self.model()
        ah=a.fit(self.x,self.y,selection=(self.q,self.y[:5]),seed=11)
        bh=b.fit(self.x,self.y,selection=(self.q,self.y[:5]*1.1),seed=11)
        self.assertEqual(ah['stages'],bh['stages'])
        for ar,br in zip(ah['curves'],bh['curves']):
            self.assertEqual(ar['training'],br['training'])
            self.assertEqual(ar['group_risk'],br['group_risk'])

if __name__=='__main__':unittest.main()
