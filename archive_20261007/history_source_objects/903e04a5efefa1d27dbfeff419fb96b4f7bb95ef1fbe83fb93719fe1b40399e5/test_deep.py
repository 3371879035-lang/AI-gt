"""Necessary continuation/role/actual-prefix checks, no broad architecture tests."""
import pickle,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from column_runtime import Model as Legacy,recommended_configs,state_hash
from deep_model import Model

def fixture(origin='direct',mechanism='induced_column'):
    rng=np.random.default_rng(221);x=rng.normal(size=(96,24));x[:,21]=np.arange(len(x))%2
    x[:,22]=180+x[:,0];x[:,23]=125+x[:,1]
    y=np.column_stack([x[:,22]+2*x[:,2],x[:,23]+.3*x[:,0]])
    q=x[:6].copy();qy=y[:6].copy()
    c=next(k for k in recommended_configs() if k['origin']==origin and k['mechanism']==mechanism)
    c.update(max_steps=12,checkpoints=[0,2,4,6,8,12])
    return c,x,y,q,qy

def bound(c):
    m=Model(c);m.bind_ids(np.arange(96),np.arange(200,206));return m

class Checks(unittest.TestCase):
    def test_legacy_full_trajectory_exact(self):
        for origin,mechanism in [('direct','induced_column'),('time','query_scaling_pc')]:
            c,x,y,q,qy=fixture(origin,mechanism)
            a=Legacy(c);a.bind_ids(np.arange(96),np.arange(200,206))
            ha=a.fit(x,y,selection=(q,qy),seed=49)
            b=bound(c);hb=b.advance(x,y,12,selection=(q,qy),seed=49)
            self.assertEqual(ha['curves'],hb['curves']);self.assertEqual(ha['stage_events'],hb['stage_events'])
            self.assertTrue(np.array_equal(a.predict(q),b.select_for_inference().predict(q)))
    def test_resume_full_net_optimizer_rng_exact(self):
        for mechanism in ('induced_column','query_scaling_pc'):
            c,x,y,q,qy=fixture(mechanism=mechanism)
            with tempfile.TemporaryDirectory() as dest:
                a=bound(c);a.advance(x,y,12,selection=(q,qy),seed=49,checkpoint_path=Path(dest)/'full.pkl',identity={'key':'test'})
                b=bound(c);b.advance(x,y,6,selection=(q,qy),seed=49,checkpoint_path=Path(dest)/'part.pkl',identity={'key':'test'})
                e=bound(c);e.advance(x,y,12,selection=(q,qy),seed=49,parent_checkpoint=Path(dest)/'part.pkl',checkpoint_path=Path(dest)/'resume.pkl',identity={'key':'test'})
                self.assertEqual(a.curves,e.curves);self.assertEqual(a.events,e.events)
                self.assertEqual(state_hash(a.net.state_dict()),state_hash(e.net.state_dict()))
                first=pickle.loads((Path(dest)/'full.pkl').read_bytes());second=pickle.loads((Path(dest)/'resume.pkl').read_bytes())
                self.assertEqual(first['numpy_rng'],second['numpy_rng']);self.assertTrue(torch.equal(first['torch_rng'],second['torch_rng']))
                for key,v in first['optimizer']['state'].items():
                    for name,t in v.items():self.assertTrue(torch.equal(t,second['optimizer']['state'][key][name]))
    def test_fixed_never_opens_selection(self):
        c,x,y,q,qy=fixture('time');m=bound(c);m.advance(x,y,4,fixed=True,selection=object(),seed=49)
        self.assertTrue(np.array_equal(m.select_for_inference().predict(q)[:,0],q[:,22]))
    def test_direct_parent_nan_independent(self):
        c,x,y,q,qy=fixture();m=bound(c);m.advance(x,y,4,fixed=True,seed=49);m.select_for_inference()
        z=q.copy();z[:,22:]=np.nan;self.assertTrue(np.array_equal(m.predict(q),m.predict(z)))
    def test_reference_roles_and_preprocessor_frozen(self):
        c,x,y,q,qy=fixture();m=bound(c);m.advance(x,y,2,fixed=True,seed=49);m.select_for_inference();h=m.pre.digest()
        m.predict(q*1.1);self.assertEqual(h,m.pre.digest())
        with self.assertRaises(ValueError):m.bind_ids(np.arange(96),np.arange(6))
        excluded=m.memory_ids[:64]
        self.assertTrue(all(not(set(m.memory_ids[s])&set(excluded)) for s in m.panel_indices(excluded)))
    def test_saved_inference_and_query_group(self):
        c,x,y,q,qy=fixture();m=bound(c);m.advance(x,y,4,fixed=True,seed=49);m.select_for_inference();p=m.predict(q)
        self.assertTrue(np.array_equal(p,pickle.loads(pickle.dumps(m)).predict(q)))
        np.testing.assert_allclose(p,np.concatenate([m.predict(q[:2]),m.predict(q[2:])]),rtol=1e-7,atol=1e-5)
    def test_checkpoint_identity_failclosed(self):
        c,x,y,q,qy=fixture()
        with tempfile.TemporaryDirectory() as dest:
            p=Path(dest)/'c.pkl';a=bound(c);a.advance(x,y,2,fixed=True,seed=49,checkpoint_path=p,identity={'key':1})
            with self.assertRaises(ValueError):bound(c).advance(x,y,4,fixed=True,seed=49,parent_checkpoint=p,identity={'key':2})

if __name__=='__main__':unittest.main(verbosity=2)
