import copy,pickle,unittest
import numpy as np
import torch
from distribution_model import create
from warm_model import WarmT2
from tiny_fixture import tiny_checkpoint
from moments import tests as primitive_tests

class WeightChecks(unittest.TestCase):
    def setUp(self):
        g=np.random.default_rng(31);self.x=g.normal(size=(40,25))
        self.x[:,22:24]=[500,120];self.x[:,24]=120
        self.y=self.x[:,22:24].copy();self.y[:,1]+=1+.2*self.x[:,0]
        self.q=self.x[:5].copy();self.q[:,0]+=.12
        self.cap=dict(experts=[tiny_checkpoint(s) for s in range(7)],parent_identity='tiny-only',
            audit_binding=dict(query_truth_present=False))
    def model(self,kind='continue',decoder='parameter_mean'):
        m=create(dict(kind=kind,decoder=decoder,max_steps=4));m.bind_capsule(self.cap);return m
    def test_numerical_primitive(self):
        self.assertEqual(primitive_tests()['numerical_checks'],8)
    def test_all_initial_complete_functions_equal_parent(self):
        for kind in ('continue','expand','hidden_block'):
            for decoder in ('parameter_mean','function_mean','gaussian_integral'):
                m=self.model(kind,decoder);m.fit(self.x,self.y,fixed=0,seed=11)
                np.testing.assert_array_equal(m.predict(self.q),self.q[:,22:24])
    def test_full_ordinary_trajectory_and_states_exact_all_topologies(self):
        for kind in ('continue','expand','hidden_block'):
            old=WarmT2(dict(kind=kind,max_steps=4));old.bind_capsule(self.cap)
            oldh=old.fit(self.x,self.y,fixed=4,seed=11)
            for decoder in ('parameter_mean','function_mean','gaussian_integral'):
                m=self.model(kind,decoder);h=m.fit(self.x,self.y,fixed=4,seed=11)
                self.assertEqual(oldh['curves'],[r['ordinary_endpoint'] for r in h['curves']])
                for key,value in old.models.state_dict().items():
                    self.assertTrue(torch.equal(value,m.models.state_dict()[key]))
    def test_same_bank_all_decoders(self):
        records=[]
        for decoder in ('parameter_mean','function_mean','gaussian_integral'):
            m=self.model('expand',decoder);h=m.fit(self.x,self.y,fixed=4,seed=11)
            records.append((m,h))
        for m,h in records[1:]:
            self.assertEqual(h['stages'],records[0][1]['stages'])
            np.testing.assert_array_equal(np.stack(m.bank),np.stack(records[0][0].bank))
    def test_predict_does_not_modify_endpoint_reference_or_moments(self):
        for decoder in ('parameter_mean','function_mean','gaussian_integral'):
            m=self.model('hidden_block',decoder);m.fit(self.x,self.y,fixed=4,seed=11)
            state=copy.deepcopy(m.models.state_dict());ref=copy.deepcopy(m.references.state_dict())
            mean=m.moments.mean.copy();bank=np.stack(m.bank)
            m.predict(self.q)
            for key,value in state.items():self.assertTrue(torch.equal(value,m.models.state_dict()[key]))
            for key,value in ref.items():self.assertTrue(torch.equal(value,m.references.state_dict()[key]))
            np.testing.assert_array_equal(mean,m.moments.mean);np.testing.assert_array_equal(bank,np.stack(m.bank))
            self.assertFalse(any('log_center' in name for name,_,_ in m.schema))
    def test_exception_restores_parameters(self):
        m=self.model();m.fit(self.x,self.y,fixed=2,seed=11);before=m._vector()
        with self.assertRaises(ValueError):m._function(np.zeros((2,2)),m.moments.mean+1)
        np.testing.assert_array_equal(before,m._vector())
    def test_function_bank_actual_round10_formula_before_average(self):
        m=self.model('expand','function_mean');m.fit(self.x,self.y,fixed=4,seed=11)
        actual=np.mean([m._function(self.q,v)[:,1] for v in m.bank],axis=0)
        np.testing.assert_allclose(actual,m.predict(self.q)[:,1],rtol=0,atol=2e-14)
        np.testing.assert_array_equal(m.predict(self.q)[:,0],self.q[:,22])
    def test_gaussian_integral_eight_antithetic_draws_actual_functions(self):
        m=self.model('continue','gaussian_integral');m.fit(self.x,self.y,fixed=4,seed=11)
        vectors=m.moments.draws();self.assertEqual(len(vectors),8)
        np.testing.assert_allclose(vectors.mean(0),m.moments.mean,atol=1e-15,rtol=0)
        actual=np.mean([m._function(self.q,v)[:,1] for v in vectors],axis=0)
        np.testing.assert_allclose(actual,m.predict(self.q)[:,1],rtol=0,atol=2e-14)
    def test_fixed_never_reads_selection(self):
        class Poison:
            def __iter__(self):raise AssertionError('Query truth accessed')
        a=self.model();b=self.model()
        a.fit(self.x,self.y,fixed=2,seed=11,selection=Poison());b.fit(self.x,self.y,fixed=2,seed=11)
        np.testing.assert_array_equal(a.predict(self.q),b.predict(self.q))
    def test_selection_never_changes_training_trajectory(self):
        a=self.model();b=self.model()
        ah=a.fit(self.x,self.y,selection=(self.q,self.y[:5]),seed=11)
        bh=b.fit(self.x,self.y,selection=(self.q,self.y[:5]*1.1),seed=11)
        self.assertEqual(ah['stages'],bh['stages'])
        self.assertEqual(a.moments.n,a.chosen_steps+1);self.assertEqual(b.moments.n,b.chosen_steps+1)
    def test_saved_query_group_invariance_and_positive(self):
        m=self.model('hidden_block','gaussian_integral');m.fit(self.x,self.y,fixed=4,seed=11)
        p=m.predict(self.q);np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(m)).predict(self.q))
        np.testing.assert_allclose(p,np.concatenate([m.predict(self.q[:2]),m.predict(self.q[2:])]),rtol=1e-7,atol=1e-5)
        self.assertTrue(np.isfinite(p).all() and np.all(p>0))

if __name__=='__main__':unittest.main()
