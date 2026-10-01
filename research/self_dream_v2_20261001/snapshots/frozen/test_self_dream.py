"""Isolation, actual learning, replay, and structural rather than seed changes."""
import copy,tempfile,unittest
import numpy as np
from architecture import DEFAULT,Model,critic,fit,disjoint
from search_policy import identity,Surrogate,proposals,replay,dream,POLICY

class Tests(unittest.TestCase):
    def data(self):
        r=np.random.default_rng(90);x=r.normal(size=(48,4));y=np.exp(4+.04*x[:,0]+.03*x[:,1]*x[:,2]);return x,y,np.arange(48)
    def history(self):
        graphs=[dict(DEFAULT),dict(DEFAULT,trunk='product',interaction='pair'),dict(DEFAULT,trunk='attention',pc=True),
          dict(DEFAULT,trunk='product',context='library')]
        return [{'id':identity(g),'parent':None,'graph':g,'search_wmape':.04+.002*i,'status':'completed','round':0,
          'gap':.001,'seconds':1.,'edit_signature':[],'rejected_edit':False} for i,g in enumerate(graphs)]
    def test_critic_no_row_logic(self):
        with self.assertRaises(ValueError):critic(dict(DEFAULT,sample_id_rules=[1]))
    def test_label_partition(self):
        with self.assertRaises(ValueError):disjoint([1,2],[2,3])
    def test_query_labels_not_predict_argument(self):
        x,y,ids=self.data();m=Model(DEFAULT,x,y,ids,90)
        with self.assertRaises(ValueError):m.predict(x[:2],ids[:2])
        with self.assertRaises(TypeError):m.predict(x[:2],query_y=y[:2])
    def test_fit_preprocessing_immutable_by_query(self):
        x,y,ids=self.data();m=Model(DEFAULT,x,y,ids,90);before=m.spline.bsplines_[0].t.copy()
        m.predict(x*100,np.arange(100,148));np.testing.assert_array_equal(before,m.spline.bsplines_[0].t)
    def test_library_save_replay(self):
        x,y,ids=self.data();g=dict(DEFAULT,trunk='product',context='library')
        m,_=fit(g,x[:32],y[:32],ids[:32],90,(x[32:],y[32:],ids[32:]),max_steps=50)
        with tempfile.TemporaryDirectory() as p:
            name=p+'/model.pkl';m.save(name);np.testing.assert_array_equal(m.predict(x[32:],ids[32:]),Model.load(name).predict(x[32:],ids[32:]))
    def test_structure_not_seed_sweep(self):
        history=self.history();cs,d=proposals(history,POLICY,1,91)
        for c in cs:
            self.assertNotIn(identity(c['graph']),{identity(h['graph']) for h in history})
            self.assertTrue(c['edits']);self.assertLessEqual(len(c['edits']),d['edit_budget'])
        self.assertTrue(any(c['graph']['trunk']=='attention' for c in cs));self.assertFalse(d['outer_or_audit_metrics_available'])
    def test_feedback_changes_learned_model(self):
        h=self.history();other=copy.deepcopy(h)
        for n in other:n['search_wmape']=.1-n['search_wmape']
        a=Surrogate(h);b=Surrogate(other);self.assertGreater(np.linalg.norm(a.weights-b.weights),.01)
        ca,_=proposals(h,POLICY,1,90);cb,_=proposals(other,POLICY,1,90)
        self.assertNotEqual([c['id'] for c in ca],[c['id'] for c in cb])
    def test_replay_requires_real_observation(self):
        h=self.history();del h[0]['search_wmape']
        with self.assertRaises(ValueError):replay(h,POLICY)
    def test_replay_parent_causality(self):
        h=self.history();h[1]['parent']=h[0]['id'];r=replay(h,POLICY)
        seq=[n['revealed'] for n in r['trace']];self.assertLess(seq.index(h[0]['id']),seq.index(h[1]['id']))
        h[1]['parent']='not_observed'
        with self.assertRaises(ValueError):replay(h,POLICY)
    def test_policy_dream_uses_saved_outcomes(self):
        p,d=dream(self.history(),POLICY,90);self.assertEqual(d['candidates'],64)
        for t in d['trials']:
            for v in t['views']:self.assertFalse(v['unknown_branches_simulated'])
    def test_all_paths_finite_gradients(self):
        x,y,ids=self.data()
        for g in [dict(DEFAULT,trunk='attention',pc=True),dict(DEFAULT,trunk='product',interaction='triple',target='raw',context='linear')]:
            m,_=fit(g,x[:32],y[:32],ids[:32],90,(x[32:],y[32:],ids[32:]),max_steps=3)
            self.assertTrue(np.isfinite(m.predict(x[32:],ids[32:])).all())
    def test_independent_functions_need_bank(self):
        with self.assertRaises(ValueError):critic(dict(DEFAULT,function_bank='independent'))
        x,y,ids=self.data();g=dict(DEFAULT,function_bank='independent',context='library')
        m,_=fit(g,x[:32],y[:32],ids[:32],90,(x[32:],y[32:],ids[32:]),max_steps=3)
        self.assertEqual(len(m.net.experts),8);self.assertTrue(np.isfinite(m.predict(x[32:],ids[32:])).all())
    def test_failure_is_not_global_component_ban(self):
        h=self.history();h[1].update(parent=h[0]['id'],edit_signature=['context:none->library'],rejected_edit=True)
        cs,d=proposals(h,POLICY,0,91,12)
        self.assertEqual(d['failure_memory_scope'],'exact parent graph plus edit signature; not a global component blacklist')
        self.assertTrue(any(c['graph']['context']=='library' and c['parent']!=h[0]['id'] for c in cs))
if __name__=='__main__':unittest.main()
