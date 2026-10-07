import unittest,pickle
import numpy as np
import torch
from whole_model import Model,Net,adapt,recommended_configs,state_hash

def data(n=42):
    rng=np.random.default_rng(192);x=rng.normal(size=(n,24));x[:,21]=np.arange(n)%2
    x[:,22]=100+2*x[:,0];x[:,23]=125+3*x[:,1]
    y=x[:,22:24]+np.column_stack([np.sin(x[:,2]),2*np.sin(x[:,3])])
    return x,y,np.arange(100,100+n)

def fitted(mode='deleted_risk',origin='time',selection=None):
    x,y,ids=data()
    c=next(dict(c) for c in recommended_configs() if c['origin']==origin and c['mechanism']==mode)
    c.update(max_steps=3,checkpoints=[0,1,3])
    m=Model(c);m.bind_ids(ids,np.arange(700,705));h=m.fit(x,y,fixed=3,selection=selection)
    return m,h,x,y

class Checks(unittest.TestCase):
    def test_exact_delete_matches_explicit_fixed_penalty(self):
        torch.manual_seed(9);p=torch.randn(12,7,dtype=torch.float64);t=torch.randn(12,2,dtype=torch.float64)
        w,f,d,h=adapt(p,t,.1)
        for i in range(len(p)):
            take=torch.arange(len(p))!=i;s=p[take];y=t[take]
            wi=torch.linalg.solve(s.T@s+len(p)*.1*torch.eye(7,dtype=p.dtype),s.T@y)
            torch.testing.assert_close(d[i],p[i]@wi,rtol=1e-10,atol=1e-10)
    def test_implicit_gradient_matches_explicit_deletion_gradient(self):
        torch.manual_seed(10);p=torch.randn(7,4,dtype=torch.float64,requires_grad=True)
        t=torch.randn(7,1,dtype=torch.float64);d=adapt(p,t,.2)[2]
        g=torch.autograd.grad(d.square().sum(),p)[0];out=[]
        for i in range(len(p)):
            s=p[torch.arange(len(p))!=i];y=t[torch.arange(len(p))!=i]
            wi=torch.linalg.solve(s.T@s+len(p)*.2*torch.eye(4,dtype=p.dtype),s.T@y)
            out.append(p[i]@wi)
        g2=torch.autograd.grad(torch.stack(out).square().sum(),p)[0]
        torch.testing.assert_close(g,g2,rtol=1e-8,atol=1e-8)
    def test_self_target_cancels_from_frozen_basis_deleted_prediction(self):
        torch.manual_seed(11);p=torch.randn(10,6,dtype=torch.float64);t=torch.randn(10,2,dtype=torch.float64)
        d=adapt(p,t)[2];t[2]+=20;d2=adapt(p,t)[2]
        torch.testing.assert_close(d[2],d2[2],rtol=1e-10,atol=1e-10)
    def test_feature_query_group_invariance(self):
        m,h,x,y=fitted()
        a=m.predict(x[:5]);b=np.concatenate([m.predict(x[:2]),m.predict(x[2:5])])
        np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-6)
    def test_direct_ignores_parent_nan_slots(self):
        m,h,x,y=fitted(origin='direct');a=m.predict(x[:5]);x[:5,22:]=np.nan
        np.testing.assert_array_equal(a,m.predict(x[:5]))
    def test_time_old_iron_exact_and_zero_checkpoint(self):
        m,h,x,y=fitted();np.testing.assert_array_equal(m.predict(x)[:,0],x[:,22])
        m.steps=0;np.testing.assert_array_equal(m.predict(x),x[:,22:24])
    def test_fixed_does_not_read_selection(self):
        a,h,x,y=fitted(selection=(np.zeros((5,1)),object()))
        b,h2,*_=fitted();np.testing.assert_array_equal(a.predict(x),b.predict(x))
    def test_query_role_overlap_rejected(self):
        c=recommended_configs()[0];m=Model(c)
        with self.assertRaises(ValueError):m.bind_ids([1,2],[2,3])
    def test_same_initialization_and_real_gradient(self):
        a,ha,x,y=fitted('fit_risk');b,hb,*_=fitted()
        self.assertEqual(ha['curves'][0]['parameter_sha256'],hb['curves'][0]['parameter_sha256'])
        self.assertGreater(sum(r['attention_gradient_norm'] for r in hb['stage_events']),0)
        self.assertNotEqual(state_hash(a.net.state_dict()),state_hash(b.net.state_dict()))
    def test_pc_energy_descends_with_same_allocation(self):
        a,ha,*_=fitted();b,hb,*_=fitted('deleted_risk_pc')
        self.assertEqual(ha['curves'][0]['parameter_sha256'],hb['curves'][0]['parameter_sha256'])
        for r in hb['stage_events']:self.assertLessEqual(r['energy_after'],r['energy_before']+1e-6)
    def test_full_support_save_load(self):
        m,h,x,y=fitted(origin='dual');b=pickle.loads(pickle.dumps(m))
        np.testing.assert_array_equal(m.predict(x),b.predict(x))
        self.assertEqual(h['curves'][-1]['all_FIT_rows_in_support'],len(x))

if __name__=='__main__':unittest.main()
