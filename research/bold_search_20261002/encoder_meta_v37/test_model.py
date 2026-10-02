import unittest,pickle,copy
import numpy as np
import torch
from model import Model,configs,updated,episode_indices
from encoder_base import state_hash

class Checks(unittest.TestCase):
    def fixture(self,origin='time',mode='encoder_adapt',budget=2):
        rng=np.random.default_rng(371)
        x=rng.normal(size=(24,24));x[:,21]=rng.integers(0,2,24)
        x[:,22]=100+2*x[:,0];x[:,23]=120+3*x[:,1]
        y=np.column_stack((x[:,22]+.3*x[:,2],x[:,23]+.5*x[:,3]))
        c=next(z for z in configs() if z['origin']==origin and z['mechanism']==mode)
        c=dict(c,max_steps=budget,checkpoints=[0,budget])
        m=Model(c);m.bind_ids(np.arange(24),np.arange(100,105))
        return m,x,y
    def test_quadratic_meta_derivative(self):
        v=torch.tensor(2.,dtype=torch.float64,requires_grad=True)
        unused=torch.tensor(3.,requires_grad=True)
        fast,n=updated(dict(v=v,unused=unused),.5*(v-1).square(),.05,True)
        self.assertEqual(float(fast['unused'].detach()),3.)
        g=torch.autograd.grad(.5*(fast['v']-4).square(),v)[0]
        self.assertAlmostEqual(float(g.detach()),(1.95-4)*.95,places=12)
    def test_episode_roles_label_blind(self):
        ids=np.arange(30);a,b=episode_indices(ids,7,4)
        self.assertFalse(set(ids[a])&set(ids[b]))
        perm=ids[::-1];c,d=episode_indices(perm,7,4)
        np.testing.assert_array_equal(ids[a],perm[c]);np.testing.assert_array_equal(ids[b],perm[d])
    def test_full_encoder_meta_update_save_load(self):
        m,x,y=self.fixture('direct');h=m.fit(x,y,fixed=2)
        self.assertTrue(all(e['meta_gradient_norm']>0 for e in h['stage_events']))
        self.assertNotEqual(h['curves'][0]['initialization_sha256'],h['curves'][-1]['initialization_sha256'])
        self.assertNotEqual(state_hash(m.net.state_dict()),state_hash(m.cached_params))
        q=x[:5].copy();q[:,22:]=np.nan;p=m.predict(q)
        np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(m)).predict(q))
        # Float32 attention/GEMM kernels may change last bits with batch shape;
        # same-batch saved inference above remains exact.
        np.testing.assert_allclose(p,np.concatenate([m.predict(q[:2]),m.predict(q[2:])]),rtol=1e-7,atol=1e-5)
    def test_fixed_does_not_read_selection(self):
        class Explodes:
            def __getitem__(self,k):raise RuntimeError('Forbidden selection')
        m,x,y=self.fixture();h=m.fit(x,y,selection=Explodes(),fixed=0)
        np.testing.assert_array_equal(m.predict(x[:5]),x[:5,22:24])
        self.assertEqual(h['steps'],0)
    def test_support_conditioning_no_metaquery_target(self):
        m,x,y=self.fixture('dual',budget=0);m.fit(x,y,fixed=0)
        m.net.train();params=dict(m.net.named_parameters())
        a,w,u,d=m.conditioned(params,x[:12],y[:12],False)
        perturbed=y.copy();perturbed[12:]+=999
        b,v,z,e=m.conditioned(params,x[:12],perturbed[:12],False)
        self.assertEqual(state_hash(a),state_hash(b));np.testing.assert_array_equal(w.detach(),v.detach())
        self.assertEqual(d,e);np.testing.assert_array_equal(u,z)
    def test_all_modes_same_episode_schedule(self):
        logs=[]
        for mode in ('episodic','head_adapt','encoder_adapt','encoder_adapt_pc'):
            m,x,y=self.fixture('time',mode,1);h=m.fit(x,y,fixed=1)
            logs.append(h['stage_events'][0]['actual_episode_role_sha256'])
            np.testing.assert_array_equal(m.predict(x[:5])[:,0],x[:5,22])
        self.assertEqual(len(set(logs)),1)
    def test_rho_zero_identity_inner_update(self):
        m,x,y=self.fixture('direct',budget=0);m.fit(x,y,fixed=0)
        params=dict(m.net.named_parameters());p,a=m.basis(params,x);loss=p.square().mean()+a
        fast,n=updated(params,loss,0.,True)
        self.assertEqual(state_hash(params),state_hash(fast))

if __name__=='__main__':unittest.main()
