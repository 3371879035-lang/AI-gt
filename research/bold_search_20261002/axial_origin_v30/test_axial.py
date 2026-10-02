import unittest,pickle,copy
import numpy as np
import torch
from axial_model import Model,Net,RowAttention,Preprocessor,DTYPE,recommended_configs,state_hash

def data(n=80):
    rng=np.random.default_rng(713);x=rng.normal(size=(n,24));x[:,21]=np.arange(n)%2
    x[:,22]=120+3*x[:,0];x[:,23]=125+3*x[:,1]
    y=np.column_stack([x[:,22]+2*np.sin(x[:,2]),x[:,23]+3*np.sin(x[:,3])]);return x,y,np.arange(100,100+n)
def cfg(mechanism='alternating_thinking',origin='time'):
    return dict(next(c for c in recommended_configs() if c['mechanism']==mechanism and c['origin']==origin),max_steps=8,checkpoints=[0,4,8],context_size=12,query_batch=8)
def fit(mechanism='alternating_thinking',origin='time',steps=8,selection=None):
    x,y,ids=data();m=Model(cfg(mechanism,origin));m.bind_ids(ids,np.arange(500,504))
    return m,m.fit(x,y,selection=selection,fixed=steps),x,y,ids

class Checks(unittest.TestCase):
    def test_row_attention_matches_explicit_dense_mask(self):
        torch.manual_seed(2);a=RowAttention();m=torch.randn(5,3,32);q=torch.randn(4,3,32)
        mout,qout,_=a(m,q)
        joined=torch.cat([m,q]);K=a.heads(a.k(joined));V=a.heads(a.v(joined));Q=a.heads(a.q(joined))
        mask=torch.full((9,9),-float('inf'));mask[:5,:5]=0;mask[5:,:5]=0
        for i in range(5,9):mask[i,i]=0
        p=(torch.einsum('ghrd,ghsd->ghrs',Q,K)/np.sqrt(8)+mask).softmax(-1)
        out=torch.einsum('ghrs,ghsd->ghrd',p,V).permute(2,0,1,3).reshape(9,3,32);out=a.out(out)
        torch.testing.assert_close(torch.cat([mout,qout]),out,rtol=1e-5,atol=1e-6)
    def test_support_state_cannot_read_other_query_features(self):
        torch.manual_seed(3);a=RowAttention();m=torch.randn(5,3,32);q=torch.randn(4,3,32)
        u,v,_=a(m,q);q[2:]+=100;u2,v2,_=a(m,q)
        self.assertTrue(torch.equal(u,u2));torch.testing.assert_close(v[:2],v2[:2],rtol=0,atol=0)
    def test_memory_row_permutation_equivariance(self):
        torch.manual_seed(4);n=Net(2,1).eval();z=torch.randn(12,7,3);cat=torch.eye(3)[torch.arange(12)%3];y=torch.randn(12,1)
        q=torch.randn(4,7,3);qc=cat[:4];order=torch.randperm(12)
        with torch.no_grad():
            n.head.weight.fill_(.02);a=n(q,qc,z,cat,y,'alternating_thinking')[0];b=n(q,qc,z[order],cat[order],y[order],'alternating_thinking')[0]
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
    def test_same_tensors_and_episode_budget(self):
        a,ha,*_=fit('alternating');b,hb,*_=fit('alternating_thinking')
        self.assertEqual(ha['curves'][0]['actual_parameter_sha256'],hb['curves'][0]['actual_parameter_sha256'])
        self.assertEqual([e['query_ID_sha256'] for e in ha['stage_events']],[e['query_ID_sha256'] for e in hb['stage_events']])
        self.assertEqual([e['support_ID_sha256'] for e in ha['stage_events']],[e['support_ID_sha256'] for e in hb['stage_events']])
        self.assertEqual(sum(e['thinking_gradient_norm'] for e in ha['stage_events']),0)
        self.assertGreater(sum(e['thinking_gradient_norm'] for e in hb['stage_events']),0)
    def test_real_field_row_label_gradient(self):
        _,h,*_=fit();self.assertGreater(sum(e['row_attention_gradient_norm'] for e in h['stage_events']),0)
        self.assertGreater(sum(e['feature_attention_gradient_norm'] for e in h['stage_events']),0)
        self.assertGreater(sum(e['label_gradient_norm'] for e in h['stage_events']),0)
        self.assertGreater(h['curves'][-1]['thinking_state_movement'],0)
    def test_pc_same_tensors_energy_and_motion(self):
        _,a,*_=fit('alternating_thinking');_,b,*_=fit('alternating_thinking_pc')
        self.assertEqual(a['curves'][0]['actual_parameter_sha256'],b['curves'][0]['actual_parameter_sha256'])
        self.assertEqual(a['curves'][0]['auxiliary'],b['curves'][0]['auxiliary'])
        for row in b['curves']:
            self.assertGreater(row['PC_movement'],0);self.assertLessEqual(row['energy_after'],row['energy_before'])
    def test_query_batch_group_invariance_and_parameter_immutability(self):
        m,_,x,*_=fit('alternating_thinking_pc');q=x[:7].copy();q[:,0]+=.03;before=state_hash(m.net.state_dict())
        a=m.predict(q);b=np.vstack([m.predict(q[:3]),m.predict(q[3:])]);np.testing.assert_allclose(a,b,rtol=0,atol=2e-5)
        self.assertEqual(before,state_hash(m.net.state_dict()))
    def test_frozen_own_labels_excluded_from_fit_query_context(self):
        m,_,x,_,ids=fit();q=x[:3];excluded=ids[:3]
        with torch.no_grad():a=m.raw_query(q,excluded).clone()
        for i in excluded:m.memory_target[np.where(m.memory_ids==i)[0][0]]+=10000
        with torch.no_grad():b=m.raw_query(q,excluded)
        self.assertTrue(torch.equal(a,b))
    def test_all_training_episode_query_labels_absent_from_support(self):
        m,h,*_=fit();self.assertTrue(all(e['support_queries_disjoint'] for e in h['stage_events']))
        excluded=m.memory_ids[:5]
        for ix in m.panel_indices(excluded):self.assertFalse(set(m.memory_ids[ix])&set(excluded))
    def test_feature_only_is_support_label_independent(self):
        m,_,x,*_=fit('feature_only')
        a=m.predict(x[:3]);m.memory_target+=10000;b=m.predict(x[:3]);np.testing.assert_array_equal(a,b)
    def test_direct_nan_parent_slots_and_old_iron(self):
        a,_,x,*_=fit(origin='direct');q=x[:4].copy();p=a.predict(q);q[:,22:]=np.nan;np.testing.assert_array_equal(p,a.predict(q))
        b,_,x,*_=fit();np.testing.assert_array_equal(b.predict(x[:4])[:,0],x[:4,22])
    def test_fit_stats_unknown_category(self):
        x,*_=data();p=Preprocessor().fit(x);q=x[:3].copy();q[:,0]+=1000;q[:,21]=80
        before=p.digest();z,c=p.transform(q);self.assertGreater(float(z[:,0,0].min()),100);self.assertTrue((c[:,-1]==1).all());self.assertEqual(p.digest(),before)
    def test_save_load_exact(self):
        m,_,x,*_=fit('alternating_thinking_pc');np.testing.assert_array_equal(m.predict(x[:4]),pickle.loads(pickle.dumps(m)).predict(x[:4]))
    def test_fixed_refit_ignores_selection(self):
        a,ha,*_=fit(selection=object());b,hb,*_=fit(selection=None);self.assertEqual(ha,hb)
        self.assertEqual(state_hash(a.net.state_dict()),state_hash(b.net.state_dict()))
    def test_actual_role_and_binding_failure(self):
        x,y,ids=data();m=Model(cfg())
        with self.assertRaises(ValueError):m.fit(x,y,fixed=0)
        with self.assertRaises(ValueError):m.bind_ids(ids,ids[:2])
    def test_zero_time_exact_parent(self):
        m,_,x,*_=fit(steps=0);np.testing.assert_array_equal(m.predict(x[:4]),x[:4,22:])

if __name__=='__main__':unittest.main()
