import copy,tempfile,unittest
import numpy as np
from residual import ResidualModel,fit,critic
from policy_program import BASE,identity,replay,action,evolve,edit_budget,propose,Surrogate
from common import disjoint

class Tests(unittest.TestCase):
    def sample(self):
        r=np.random.default_rng(90);x=r.normal(size=(60,4));p=100+2*x[:,0];y=p+np.sin(x[:,1]);parts=p[:,None]+r.normal(size=(60,8))
        return x,y,p,parts,np.arange(60)
    def hist(self):
        graphs=[{'family':'product','input':'raw','head':'residual','pc':False},
           {'family':'attention','input':'expert_contrast','head':'residual','pc':True},
           {'family':'ridge','input':'expert_contrast','head':'residual','pc':False},
           {'family':'kernel','input':'expert_contrast','head':'residual','pc':False}]
        return [{'id':identity(g),'parent':None,'graph':g,'utility':.1-i*.05,'seconds':1.,'status':'completed','round':0} for i,g in enumerate(graphs)]
    def test_query_boundary(self):
        with self.assertRaises(ValueError):disjoint([1,2],[2,3])
        x,y,p,parts,ids=self.sample();m=ResidualModel(self.hist()[0]['graph'],x,y,p,parts,ids,90)
        with self.assertRaises(ValueError):m.predict(x,p,parts,ids)
        with self.assertRaises(TypeError):m.predict(x,p,parts,query_y=y)
    def test_preprocessing_fit_only(self):
        x,y,p,parts,ids=self.sample();m=ResidualModel(self.hist()[2]['graph'],x,y,p,parts,ids,90);before=m.center.copy();m.mix=.5
        m.predict(x*100,p,parts,np.arange(100,160));np.testing.assert_array_equal(before,m.center)
    def test_official_parent_is_zero_epoch(self):
        a=self.sample();f=[v[:40] for v in a];q=[v[40:] for v in a];m,r=fit(self.hist()[0]['graph'],f,q,90,max_steps=2)
        self.assertTrue(r['curves'][0]['parent_control']);self.assertGreaterEqual(r['score_delta_vs_same_nested_T2'],0)
        self.assertIn('nonzero_delta_vs_same_nested_T2',r)
    def test_pc_gradients_and_exact_replay(self):
        a=self.sample();f=[v[:40] for v in a];q=[v[40:] for v in a]
        g=dict(self.hist()[1]['graph'],head='sign_magnitude');m,r=fit(g,f,q,90,max_steps=3)
        self.assertTrue(np.isfinite(m.correction(q[0],q[2],q[3])).all())
        m.mix=.5
        with tempfile.TemporaryDirectory() as d:
            p=d+'/m.pkl';m.save(p);np.testing.assert_array_equal(m.predict(q[0],q[2],q[3],q[4]),ResidualModel.load(p).predict(q[0],q[2],q[3],q[4]))
    def test_schema_critic(self):
        with self.assertRaises(ValueError):critic(dict(self.hist()[0]['graph'],sample_rule=1))
        with self.assertRaises(ValueError):critic(dict(self.hist()[2]['graph'],pc=True))
    def test_replay_hidden_outcomes(self):
        h=self.hist();bad=copy.deepcopy(h);del bad[0]['utility']
        with self.assertRaises(ValueError):replay(bad,BASE)
        c={'id':h[0]['id'],'parent':None,'graph':h[0]['graph'],'utility':100}
        with self.assertRaises(ValueError):action(BASE,[c],[],4,4)
    def test_same_batch_parent_causality(self):
        h=self.hist();h[1]['parent']=h[0]['id'];r=replay(h,BASE,budget=4)
        batches={n:i for i,b in enumerate(r['trace']) for n in b['revealed_batch']}
        self.assertGreater(batches[h[1]['id']],batches[h[0]['id']])
    def test_program_changes_actions(self):
        h=self.hist();c=[{k:n[k] for k in ('id','parent','graph')} for n in h]
        a=action(dict(BASE,batch='full'),c,[],4,4);b=action(dict(BASE,batch='adaptive'),c,[],4,4)
        self.assertNotEqual(len(a),len(b))
        self.assertEqual(action(dict(BASE,stop='plateau',stall_limit=2),c,h,4,4,stall=2),[])
    def test_meta_confirmation_is_not_selection(self):
        p,r=evolve(self.hist(),BASE,90);self.assertFalse(r['suffix_used_to_select_program']);self.assertFalse(r['suffix_nonselecting_replay']['unseen_outcomes_simulated'])
    def test_feedback_relearns_actual_model(self):
        h=self.hist();v=copy.deepcopy(h)
        for n in v:n['utility']=-n['utility']
        self.assertGreater(np.linalg.norm(Surrogate(h).coef-Surrogate(v).coef),.01)
    def test_annealing_and_no_repeat(self):
        self.assertEqual(edit_budget(0,3),3);self.assertEqual(edit_budget(2,3),1)
        h=self.hist();cs,r=propose(h,BASE,1,3,90)
        self.assertTrue(cs)
        self.assertTrue(all(c['id'] not in {n['id'] for n in h} for c in cs));self.assertFalse(r['no_outer_or_official_score'] is False)
    def test_implementation_failure_is_not_numeric_defeat(self):
        h=self.hist();h[0]={'id':h[0]['id'],'parent':None,'graph':h[0]['graph'],'status':'implementation_failure','seconds':1.}
        self.assertEqual(Surrogate(h).n,3);self.assertTrue(replay(h,BASE)['all_outcomes_real'])
if __name__=='__main__':unittest.main()
