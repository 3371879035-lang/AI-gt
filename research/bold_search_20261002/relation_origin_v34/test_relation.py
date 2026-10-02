import pickle, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from relation_model import Preprocessor, GraphAttention, Net, create, recommended_configs, state_hash, allowed_edges, topology_from_score, graph_weights

def fixture():
    rng=np.random.default_rng(317);x=rng.normal(size=(40,24));x[:,21]=np.arange(40)%3
    y=np.stack([220+4*x[:,0],110+3*x[:,1]+x[:,2]*x[:,3]],1)
    x[:,22:]=y+rng.normal(size=(40,2))
    return x,y

def fit(origin='time',mechanism='learned_graph',steps=4):
    x,y=fixture();c=next(c for c in recommended_configs() if c['origin']==origin and c['mechanism']==mechanism)
    a=create(c);a.bind_ids(np.arange(len(x)),[100]);h=a.fit(x,y,selection=object(),fixed=steps)
    return a,h,x,y

class Tests(unittest.TestCase):
    def test_hard_forward_and_surrogate_derivative(self):
        s=torch.tensor([[[.2,-.2,.3],[.1,.4,-.1],[-.1,.2,.4]]],requires_grad=True)
        b=torch.tensor(0.,requires_grad=True);a,e=topology_from_score(s,b)
        self.assertTrue(torch.equal(a.detach(),a.detach().round()))
        probe=torch.arange(9.).reshape(1,3,3);(a*probe).sum().backward()
        expected=probe*s.detach().sigmoid()*(1-s.detach().sigmoid())*allowed_edges(3)[None]
        torch.testing.assert_close(s.grad,expected)
        self.assertGreater(float(s.grad.abs().sum()),0)
    def test_structural_direction_and_probability_mass(self):
        score=torch.zeros(1,3,3);a,_=topology_from_score(score,torch.tensor(10.))
        weights=graph_weights(torch.zeros(2,1,3,3),a)
        self.assertTrue(torch.equal(weights[...,0],torch.zeros_like(weights[...,0])))
        self.assertTrue(torch.equal(weights.diagonal(dim1=-2,dim2=-1),torch.zeros(2,1,3)))
        torch.testing.assert_close(weights.sum(-1),torch.ones(2,1,3))
        expected=torch.tensor([[[[0.,.5,.5],[0.,0.,1.],[0.,1.,0.]]]]).expand(2,-1,-1,-1)
        torch.testing.assert_close(weights,expected)
    def test_empty_row_deterministic_legal_backoff(self):
        score=torch.full((2,3,3),-100.);a,e=topology_from_score(score,torch.tensor(0.),False)
        self.assertTrue(e.all());self.assertTrue(torch.equal(a.sum(-1),torch.ones(2,3)))
        self.assertTrue(torch.equal(a*~allowed_edges(3)[None],torch.zeros_like(a)))
        w=graph_weights(torch.randn(4,2,3,3),a);self.assertTrue(torch.isfinite(w).all())
        torch.testing.assert_close(w.sum(-1),torch.ones(4,2,3))
    def test_shared_graph_independent_of_query_values(self):
        torch.manual_seed(4);m=GraphAttention();x=torch.randn(3,23,32)
        _,d=m(x,'learned_graph');_,e=m(x*100,'learned_graph')
        self.assertEqual(d['topology_sha256'],e['topology_sha256'])
    def test_column_cosine_and_bilinear_formula(self):
        torch.manual_seed(3);m=GraphAttention()
        h=m.col_head/m.col_head.norm(dim=-1,keepdim=True);t=m.col_tail/m.col_tail.norm(dim=-1,keepdim=True)
        torch.testing.assert_close(m.column_score(),h@t.transpose(-1,-2))
        x=torch.randn(1,23,32);a,_=m.adjacency('unmasked_readout')
        q=m.weight(x).reshape(1,23,4,8).transpose(1,2)
        v=m.value(x).reshape(1,23,4,8).transpose(1,2)
        scores=torch.einsum('bhid,hd,bhjd->bhij',q,m.relation,q)/np.sqrt(8)
        w=graph_weights(scores,a)
        exact=m.out((w@v).transpose(1,2).reshape(1,23,32))
        torch.testing.assert_close(m(x,'unmasked_readout')[0],exact)
    def test_trainable_topology_can_cross_threshold(self):
        score=torch.full((1,3,3),-.03,requires_grad=True)
        opt=torch.optim.SGD([score],lr=.1)
        first=topology_from_score(score,torch.tensor(0.))[0].detach().clone()
        for _ in range(10):
            opt.zero_grad();a,_=topology_from_score(score,torch.tensor(0.))
            (-a[:,0,2]).sum().backward();opt.step()
        last=topology_from_score(score,torch.tensor(0.))[0].detach()
        self.assertFalse(torch.equal(first,last))
    def test_actual_same_initial_allocation(self):
        hashes=[]
        for c in [c for c in recommended_configs() if c['origin']=='time']:
            torch.manual_seed(4);a=Net(3,1);a.configure(c['mechanism']);hashes.append(state_hash(a.state_dict()))
        self.assertEqual(len(set(hashes)),1)
    def test_zero_time_exact_parent(self):
        a,h,x,y=fit(steps=0);np.testing.assert_array_equal(a.predict(x),x[:,22:])
    def test_direct_ignores_parent_nan(self):
        a,h,x,y=fit('direct');q=x.copy();q[:,22:]=np.nan
        np.testing.assert_array_equal(a.predict(q),a.predict(x))
    def test_fixed_never_reads_selection(self):
        a,h,x,y=fit();self.assertEqual(h['steps'],4)
        self.assertTrue(all('selection' not in c for c in h['curves']))
    def test_actual_topology_relation_readout_gradients(self):
        a,h,x,y=fit()
        for k in ('topology_gradient_norm','relation_gradient_norm','readout_gradient_norm'):
            self.assertGreater(sum(e[k] for e in h['stage_events']),0)
        self.assertGreater(h['curves'][-1]['topology_RMS_movement'],0)
        self.assertEqual(h['curves'][-1]['closed_edge_mass_max'],0)
    def test_frozen_topology_is_immutable(self):
        a,h,x,y=fit(mechanism='frozen_graph')
        self.assertEqual(sum(e['topology_gradient_norm'] for e in h['stage_events']),0)
        self.assertEqual(h['curves'][-1]['topology_RMS_movement'],0)
        self.assertEqual(h['curves'][0]['topology_sha256'],h['curves'][-1]['topology_sha256'])
        self.assertNotEqual(h['curves'][0]['actual_parameter_sha256'],h['curves'][-1]['actual_parameter_sha256'])
    def test_fixed_relation_is_immutable(self):
        a,h,x,y=fit(mechanism='learned_fixed_relation')
        self.assertEqual(sum(e['relation_gradient_norm'] for e in h['stage_events']),0)
        self.assertEqual(h['curves'][-1]['relation_RMS_movement'],0)
    def test_pc_same_aux_energy_and_real_movement(self):
        torch.manual_seed(8);a=Net(2,1);z=torch.randn(4,21);cat=torch.tensor([[1.,0.,0.]]).expand(4,-1)
        _,u,d=a(z,cat,'learned_graph');_,v,e=a(z,cat,'learned_graph_pc')
        torch.testing.assert_close(u,v);self.assertLess(e['energy_after'],e['energy_before']);self.assertGreater(e['PC_movement'],0)
    def test_saved_inference_and_graph_exact(self):
        a,h,x,y=fit(mechanism='learned_graph_pc');b=pickle.loads(pickle.dumps(a))
        np.testing.assert_array_equal(a.predict(x),b.predict(x));self.assertEqual(a.pre.digest(),b.pre.digest())
        self.assertEqual(state_hash(a.net.state_dict()),state_hash(b.net.state_dict()))
    def test_query_grouping_and_permutation(self):
        a,h,x,y=fit();p=a.predict(x)
        np.testing.assert_allclose(p,np.concatenate([a.predict(x[:13]),a.predict(x[13:])]),rtol=1e-6,atol=1e-5)
        order=np.arange(len(x))[::-1];np.testing.assert_allclose(p[order],a.predict(x[order]),rtol=1e-6,atol=1e-5)
    def test_fit_statistics_unknown_category(self):
        x,y=fixture();p=Preprocessor().fit(x);digest=p.digest();q=x[:3].copy();q[:,21]=1000;q[:,:21]*=100
        _,cat=p.transform(q);self.assertEqual(digest,p.digest());self.assertTrue(torch.equal(cat[:,-1],torch.ones(3)))
    def test_actual_role_intersection(self):
        a=create(recommended_configs()[0])
        with self.assertRaises(ValueError):a.bind_ids([1,2],[2])
    def test_pc_old_iron_exact(self):
        a,h,x,y=fit(mechanism='learned_graph_pc');np.testing.assert_array_equal(a.predict(x)[:,0],x[:,22])

if __name__=='__main__':unittest.main()
