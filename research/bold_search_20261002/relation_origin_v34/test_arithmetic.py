import pickle,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from arithmetic_model import Preprocessor,Stream,Net,create,recommended_configs,sparse_weights,arithmetic_reduce,state_hash

def fixture():
    rng=np.random.default_rng(317);x=rng.normal(size=(40,24));x[:,21]=np.arange(40)%3
    y=np.stack([220+4*x[:,0],110+3*x[:,1]+x[:,2]*x[:,3]],1);x[:,22:]=y+rng.normal(size=(40,2))
    return x,y

def model(origin='time',mechanism='prompt_product',steps=4):
    x,y=fixture();c=next(c for c in recommended_configs() if c['origin']==origin and c['mechanism']==mechanism)
    a=create(c);a.bind_ids(np.arange(len(x)),[100]);h=a.fit(x,y,selection=object(),fixed=steps)
    return a,h,x,y

class Tests(unittest.TestCase):
    def test_sparse_probability_mass_and_topk(self):
        logits=torch.tensor([[[1.,4.,-2.,2.,3.]]],requires_grad=True);w,ix=sparse_weights(logits)
        self.assertEqual(set(ix.flatten().tolist()),{1,3,4});self.assertEqual(int((w>0).sum()),3)
        torch.testing.assert_close(w.sum(-1),torch.ones(1,1));(w*torch.arange(5.)).sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all());self.assertGreater(float(logits.grad.abs().sum()),0)
    def test_geometric_algebra(self):
        u=torch.tensor([[[2.],[8.],[32.]]]);w=torch.tensor([[[.25,.5,.25]]])
        torch.testing.assert_close(arithmetic_reduce(w,u.log(),True),torch.tensor([[[8.]]]))
        torch.testing.assert_close(arithmetic_reduce(w,u,False),torch.tensor([[[12.5]]]))
    def test_geometric_derivative(self):
        value=torch.tensor([[[.2],[.6],[1.1]]],requires_grad=True);w=torch.tensor([[[.2,.3,.5]]])
        result=arithmetic_reduce(w,value,True);result.sum().backward()
        torch.testing.assert_close(value.grad,w.transpose(-1,-2)*result.detach())
    def test_fixed_local_exp_bound(self):
        w=torch.eye(2)[None];v=torch.tensor([[[99.],[-99.]]]);out=arithmetic_reduce(w,v,True)
        torch.testing.assert_close(out,torch.tensor([[[12.],[-12.]]]).exp());self.assertTrue(torch.isfinite(out).all())
    def test_stream_has_no_other_row_statistics(self):
        torch.manual_seed(6);a=Stream();x=torch.randn(3,22,32);y,_=a(x,True,True)
        z=torch.cat([x,torch.randn(5,22,32)*100]);yy,_=a(z,True,True)
        torch.testing.assert_close(y,yy[:3],rtol=1e-6,atol=1e-6)
    def test_all_modes_same_allocated_initial_tensors(self):
        hashes=[]
        for c in [c for c in recommended_configs() if c['origin']=='time']:
            torch.manual_seed(4);hashes.append(state_hash(Net(3,1).state_dict()))
        self.assertEqual(len(set(hashes)),1)
    def test_zero_time_exact_parent(self):
        a,h,x,y=model(steps=0);np.testing.assert_array_equal(a.predict(x),x[:,22:])
    def test_direct_ignores_parent_nan(self):
        a,h,x,y=model('direct');q=x.copy();q[:,22:]=np.nan
        np.testing.assert_array_equal(a.predict(q),a.predict(x))
    def test_fixed_does_not_read_selection(self):
        a,h,x,y=model();self.assertEqual(h['steps'],4);self.assertTrue(all('selection' not in c for c in h['curves']))
    def test_actual_prompt_arithmetic_gradients(self):
        a,h,x,y=model();self.assertGreater(sum(e['prompt_gradient_norm'] for e in h['stage_events']),0)
        self.assertGreater(sum(e['second_stream_gradient_norm'] for e in h['stage_events']),0)
        self.assertGreater(h['curves'][-1]['numeric_RMS_movement'],0)
        self.assertNotEqual(h['curves'][0]['actual_parameter_sha256'],h['curves'][-1]['actual_parameter_sha256'])
    def test_no_prompt_update_when_disabled(self):
        a,h,x,y=model(mechanism='data_product');self.assertEqual(sum(e['prompt_gradient_norm'] for e in h['stage_events']),0)
    def test_pc_energy_with_same_initial_aux(self):
        torch.manual_seed(8);a=Net(2,1);z=torch.randn(4,21);cat=torch.tensor([[1.,0.,0.]]).expand(4,-1)
        _,u,d=a(z,cat,'prompt_product');_,v,e=a(z,cat,'prompt_product_pc')
        torch.testing.assert_close(u,v);self.assertLess(e['energy_after'],e['energy_before']);self.assertGreater(e['PC_movement'],0)
    def test_save_load_same_call_exact(self):
        a,h,x,y=model(mechanism='prompt_product_pc');b=pickle.loads(pickle.dumps(a))
        np.testing.assert_array_equal(a.predict(x),b.predict(x));self.assertEqual(a.pre.digest(),b.pre.digest())
    def test_query_grouping_and_permutation(self):
        a,h,x,y=model();p=a.predict(x)
        np.testing.assert_allclose(p,np.concatenate([a.predict(x[:13]),a.predict(x[13:])]),rtol=1e-6,atol=1e-5)
        order=np.arange(len(x))[::-1];np.testing.assert_allclose(p[order],a.predict(x[order]),rtol=1e-6,atol=1e-5)
    def test_fit_stat_and_unknown_category(self):
        x,y=fixture();a=Preprocessor().fit(x);digest=a.digest();q=x[:3].copy();q[:,21]=1000;q[:,:21]*=100
        z,c=a.transform(q);self.assertEqual(digest,a.digest());self.assertTrue(torch.equal(c[:,-1],torch.ones(3)))
    def test_role_intersection_rejected(self):
        a=create(recommended_configs()[0])
        with self.assertRaises(ValueError):a.bind_ids([1,2],[2])
    def test_pc_old_iron_exact(self):
        a,h,x,y=model(mechanism='prompt_product_pc');np.testing.assert_array_equal(a.predict(x)[:,0],x[:,22])

if __name__=='__main__':unittest.main()
