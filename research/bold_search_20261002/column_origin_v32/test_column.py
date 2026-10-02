import sys,pickle,unittest
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from column_model import Attention,Column,Net,Preprocessor,Model,recommended_configs,DTYPE,state_hash

def data():
    rng=np.random.default_rng(22);x=rng.normal(size=(96,24));x[:,21]=np.arange(96)%3
    x[:,22]=180+x[:,0];x[:,23]=125+x[:,1];y=np.column_stack([x[:,22]+2*x[:,2],x[:,23]+.3*x[:,0]])
    return x,y,x[:5].copy()
def config(origin='time',mechanism='query_scaling_pc'):
    return next(c for c in recommended_configs() if c['origin']==origin and c['mechanism']==mechanism)
def fit(c=None,steps=4):
    x,y,q=data();m=Model(c or config());m.bind_ids(np.arange(len(x)),np.arange(200,205));h=m.fit(x,y,fixed=steps,selection=object(),seed=49)
    return m,h,x,y,q

class Checks(unittest.TestCase):
    def test_qassmax_initial_function(self):
        torch.manual_seed(4);a=Attention(32);q=torch.randn(3,7,32);m=torch.randn(3,11,32)
        p=a(q,m)[0]
        self.assertTrue(torch.equal(p,a(q,m,'length')[0]));self.assertTrue(torch.equal(p,a(q,m,'query')[0]))
    def test_qassmax_formula(self):
        a=Attention(32);q=torch.randn(3,4,7,8)
        with torch.no_grad():a.gate[-1].bias.fill_(.2);a.base[-1].bias.fill_(1.3)
        factor=a.base(q.new_tensor(np.log(11)).reshape(1,1)).reshape(1,4,1,8)*(1+torch.tanh(a.gate(q)))
        torch.testing.assert_close(factor,torch.full_like(factor,1.3*(1+np.tanh(.2))))
        self.assertTrue(bool((1+torch.tanh(a.gate(q))>0).all()))
    def test_column_query_cannot_update_support(self):
        torch.manual_seed(4);a=Column();s=torch.randn(17,22,32);q=torch.randn(5,22,32)
        m,p,*_=a(s,q,'plain');changed=a(s,100*q,'plain')
        self.assertTrue(torch.equal(m,changed[0]));self.assertFalse(torch.equal(p,changed[1]))
    def test_column_support_permutation(self):
        a=Column();s=torch.randn(17,22,32);q=torch.randn(5,22,32)
        p=a(s,q,'plain')[1];r=a(s.flip(0),q,'plain')[1]
        torch.testing.assert_close(p,r,rtol=2e-5,atol=2e-6)
    def test_repeated_groups_correct(self):
        a=Net(3,1);z=torch.arange(42,dtype=DTYPE).reshape(2,7,3);g=a.groups(z)
        self.assertTrue(torch.equal(g[:,:,0],z.reshape(2,21)))
        self.assertTrue(torch.equal(g[:,:,1],z.reshape(2,21)[:,(torch.arange(21)+1)%21]))
        self.assertTrue(torch.equal(g[:,:,2],z.reshape(2,21)[:,(torch.arange(21)+3)%21]))
    def test_plain_scaled_state_gradient(self):
        for kind in ('length_scaling','query_scaling'):
            m,h,*_=fit(config(mechanism=kind));self.assertGreater(sum(e['column_gradient_norm'] for e in h['stage_events']),0)
            self.assertGreater(sum(e['inducing_gradient_norm'] for e in h['stage_events']),0)
            self.assertGreater(sum(e['label_gradient_norm'] for e in h['stage_events']),0)
            if kind=='query_scaling':self.assertGreater(sum(e['query_scaling_gradient_norm'] for e in h['stage_events']),0)
    def test_all_same_tensors_and_episodes(self):
        runs=[fit(config(mechanism=k)) for k in ('row_only','induced_column','length_scaling','query_scaling','query_scaling_pc')]
        self.assertEqual(len({h['curves'][0]['actual_parameter_sha256'] for _,h,*_ in runs}),1)
        histories=[[(e['query_ID_sha256'],e['support_ID_sha256']) for e in h['stage_events']] for _,h,*_ in runs]
        self.assertTrue(all(h==histories[0] for h in histories))
        self.assertEqual(sum(e['column_gradient_norm'] for e in runs[0][1]['stage_events']),0)
    def test_pc_energy_shared_aux(self):
        a,ha,*_=fit(config(mechanism='query_scaling'));b,hb,*_=fit()
        self.assertEqual(ha['curves'][0]['auxiliary'],hb['curves'][0]['auxiliary'])
        self.assertGreater(hb['curves'][0]['PC_movement'],0.)
        self.assertLess(hb['curves'][0]['energy_after'],hb['curves'][0]['energy_before'])
    def test_initial_time_parent_and_old_iron(self):
        m,h,x,y,q=fit(steps=0);self.assertTrue(np.array_equal(m.predict(q),q[:,22:]))
        m,h,x,y,q=fit();self.assertTrue(np.array_equal(m.predict(q)[:,0],q[:,22]))
    def test_direct_nan_parent(self):
        m,h,x,y,q=fit(config('direct'),4);z=q.copy();z[:,22:]=np.nan
        self.assertTrue(np.array_equal(m.predict(q),m.predict(z)))
    def test_fixed_selection_not_opened(self):
        a,h,x,y,q=fit();b=Model(config());b.bind_ids(np.arange(len(x)),np.arange(200,205));b.fit(x,y,fixed=4,selection=(None,None),seed=49)
        self.assertTrue(np.array_equal(a.predict(q),b.predict(q)))
    def test_query_group_and_saved_inference(self):
        m,h,x,y,q=fit();p=m.predict(q)
        np.testing.assert_allclose(p,m.predict(q[::-1])[::-1],rtol=1e-7,atol=1e-5)
        np.testing.assert_allclose(p,np.concatenate([m.predict(q[:2]),m.predict(q[2:])]),rtol=1e-7,atol=1e-5)
        self.assertTrue(np.array_equal(p,pickle.loads(pickle.dumps(m)).predict(q)))
    def test_support_excludes_whole_fit_query_chunk(self):
        m,h,x,y,q=fit();ids=m.memory_ids[:64]
        self.assertTrue(all(not(set(m.memory_ids[i])&set(ids)) for i in m.panel_indices(ids)))
    def test_identity_and_preprocessing_boundaries(self):
        with self.assertRaises(ValueError):Model(config()).bind_ids(np.arange(96),np.arange(5))
        x,y,q=data();pre=Preprocessor().fit(x);old=pre.digest();q[:,0]=1e5;q[:,21]=100;pre.transform(q)
        self.assertEqual(old,pre.digest())

if __name__=='__main__':unittest.main(verbosity=1)
