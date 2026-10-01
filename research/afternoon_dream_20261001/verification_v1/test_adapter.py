"""Isolation, control equivalence and contextual inference checks."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from adapter import Adapter,DEFAULT,critic,fit,DOMAINS
from residual import fit as legacy_fit
from policy_program import replay,BASE,action

def fixture():
    r=np.random.default_rng(24);n=36;q=12
    x=r.normal(size=(n,22));p=120+r.normal(size=n);y=p+r.normal(size=n)
    parts=p[:,None]+r.normal(size=(n,8));qx=r.normal(size=(q,22));qp=120+r.normal(size=q)
    d={'fit_x':x,'fit_y':y,'fit_parent':p,'fit_parts':parts,'fit_ids':np.arange(n).astype(str),'fit_sizes':np.full(n,24.),
       'query_x':qx,'query_y':qp+r.normal(size=q),'query_parent':qp,'query_parts':qp[:,None]+r.normal(size=(q,8)),
       'query_ids':np.arange(100,100+q).astype(str),'episode_count':np.array(3)}
    for key in ('x','y','parent','parts','ids','sizes'):d['aug_'+key]=np.concatenate([d['fit_'+key]]*3)
    d['aug_sizes']=np.r_[np.full(n,24.),np.full(n,18.),np.full(n,28.)]
    for e in range(3):
        query=np.arange(e*12,(e+1)*12);mem=np.setdiff1d(np.arange(n),query)
        for prefix,ix in [('query',query),('memory',mem)]:
            for key in ('x','y','parent','parts','ids','sizes'):d[f'e{e}_{prefix}_{key}']=d['fit_'+key][ix].copy()
    return d

class Checks(unittest.TestCase):
    def test_exact_legacy_control(self):
        d=fixture();a=[d['fit_'+k] for k in ('x','y','parent','parts','ids')];b=[d['query_'+k] for k in ('x','y','parent','parts','ids')]
        oldg={k:v for k,v in DEFAULT.items() if k!='curriculum'}
        old,r1=legacy_fit(oldg,a,b,17,50);new,r2=fit(DEFAULT,d,17,50)
        np.testing.assert_array_equal(old.predict(b[0],b[2],b[3],b[4]),new.predict(b[0],b[2],b[3],b[4]))
        self.assertEqual(r1['selected_steps'],r2['selected_steps']);self.assertEqual(r1['mix'],r2['mix'])
    def test_context_fit_and_roundtrip(self):
        d=fixture();g=dict(DEFAULT,family='context_attention');m,r=fit(g,d,18,2);m.mix=1
        p=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'m.pkl';m.save(path);q=Adapter.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
        np.testing.assert_array_equal(p,q);self.assertTrue(np.isfinite(p).all())
    def test_query_labels_absent_prediction(self):
        d=fixture();m=Adapter(dict(DEFAULT,family='context_attention'),d,19);m.mix=1
        p=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);d['query_y'][:]=1e8
        np.testing.assert_array_equal(p,m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
    def test_context_episode_overlap_rejected(self):
        d=fixture();d['e0_memory_ids'][0]=d['e0_query_ids'][0]
        with self.assertRaises(ValueError):Adapter(dict(DEFAULT,family='context_attention'),d,20)
    def test_support_self_query_rejected(self):
        d=fixture();m=Adapter(DEFAULT,d,21)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])
    def test_reliability_supervision_finite(self):
        d=fixture();m,r=fit(dict(DEFAULT,curriculum='multi_fit',input='reliability'),d,22,2)
        self.assertTrue(np.isfinite(r['search_wmape']))
    def test_context_kernel(self):
        d=fixture();m,r=fit(dict(DEFAULT,family='context_kernel',head='residual',pc=False),d,23,2)
        self.assertTrue(np.isfinite(r['search_wmape']))
    def test_invalid_context_curriculum_rejected(self):
        with self.assertRaises(ValueError):critic(dict(DEFAULT,family='context_attention',curriculum='multi_fit'))
    def test_single_teacher_size_rejected(self):
        with self.assertRaises(ValueError):critic(dict(DEFAULT,input='reliability'))
    def test_policy_outcome_rejected(self):
        with self.assertRaises(ValueError):action(BASE,[{'id':'x','parent':None,'graph':DEFAULT,'score':10}],[],1,1)
    def test_replay_unknown_parent_rejected(self):
        with self.assertRaises(ValueError):replay([{'id':'x','parent':'unknown','status':'completed','graph':DEFAULT,'utility':1,'seconds':1}],BASE)
    def test_deadline_config(self):
        from resource_runner import expired
        self.assertFalse(expired())

if __name__=='__main__':unittest.main(verbosity=2)
