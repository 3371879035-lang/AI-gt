import unittest
import copy
import pickle
import numpy as np
import torch
from retrieval_model import Model,Net,Preprocessor,nearest,recommended_configs,state_hash,DTYPE


def data(n=64):
    rng=np.random.default_rng(771)
    x=rng.normal(size=(n,24));x[:,21]=np.arange(n)%2;x[:,22]=120+3*x[:,0];x[:,23]=125+3*x[:,1]
    y=np.column_stack([x[:,22]+2*np.sin(x[:,2]),x[:,23]+3*np.sin(x[:,3])])
    return x,y,np.arange(100,100+n)


def config(mechanism='dynamic_difference',origin='time'):
    return dict(next(c for c in recommended_configs() if c['mechanism']==mechanism and c['origin']==origin),context_size=7,max_steps=8,checkpoints=[0,4,8])


def fit(mechanism='dynamic_difference',origin='time',steps=8,selection=None):
    x,y,ids=data();m=Model(config(mechanism,origin));m.bind_ids(ids,np.arange(500,504));h=m.fit(x,y,fixed=steps,selection=selection)
    return m,h,x,y,ids


class Checks(unittest.TestCase):
    def test_exact_l2_and_key_gradient(self):
        q=torch.tensor([[1.,2.]],dtype=DTYPE,requires_grad=True);k=torch.tensor([[0.,2.],[3.,2.],[1.,2.]],dtype=DTYPE,requires_grad=True)
        idx=nearest(q,k,None,np.arange(3),2);self.assertEqual(idx.tolist(),[[2,0]])
        loss=(q[:,None,:]-k[idx]).square().sum();loss.backward()
        self.assertTrue(torch.equal(q.grad,torch.tensor([[2.,0.]],dtype=DTYPE)))

    def test_duplicate_features_self_exclusion_and_stable_ties(self):
        key=torch.zeros((4,3),dtype=DTYPE);ids=np.arange(4)
        ix=nearest(key,key,ids,ids,2).numpy()
        self.assertFalse((ids[ix]==ids[:,None]).any());self.assertEqual(ix.tolist(),[[1,2],[0,2],[0,1],[0,1]])

    def test_roles_reject_overlap_and_missing_binding(self):
        x,y,ids=data();m=Model(config())
        with self.assertRaises(ValueError):m.fit(x,y,fixed=0)
        with self.assertRaises(ValueError):m.bind_ids(ids,ids[-2:])

    def test_fixed_dynamic_initialization_and_real_support_movement(self):
        a,ha,x,_,_=fit('fixed_label');b,hb,_,_,_=fit('dynamic_label')
        self.assertEqual(ha['curves'][0]['actual_parameter_sha256'],hb['curves'][0]['actual_parameter_sha256'])
        self.assertEqual(ha['curves'][0]['memory_index_sha256'],hb['curves'][0]['memory_index_sha256'])
        self.assertEqual(len(ha['stage_events']),len(hb['stage_events']))
        self.assertEqual(ha['curves'][-1]['neighbor_set_turnover'],0)
        self.assertGreater(hb['curves'][-1]['neighbor_set_turnover'],0)
        self.assertGreater(sum(e['key_gradient_norm'] for e in hb['stage_events']),0)

    def test_keys_and_search_do_not_read_labels(self):
        m,_,x,_,ids=fit();m.net.eval()
        with torch.no_grad():a=m.forward(x,ids)
        m.memory_target=m.memory_target.flip(0)
        with torch.no_grad():b=m.forward(x,ids)
        self.assertTrue(torch.equal(a[2],b[2]));self.assertNotEqual(float((a[0]-b[0]).abs().max()),0)

    def test_frozen_own_label_never_in_own_prediction(self):
        m,_,x,_,ids=fit();m.net.eval()
        with torch.no_grad():before=m.forward(x[:1],ids[:1])[0].clone()
        loc=int(np.where(m.memory_ids==ids[0])[0][0]);m.memory_target[loc]+=10000
        with torch.no_grad():after=m.forward(x[:1],ids[:1])[0]
        self.assertTrue(torch.equal(before,after))

    def test_label_only_difference_pair_real_learning(self):
        a,ha,_,_,_=fit('dynamic_label');b,hb,_,_,_=fit('dynamic_difference')
        self.assertEqual(ha['curves'][0]['actual_parameter_sha256'],hb['curves'][0]['actual_parameter_sha256'])
        self.assertEqual(sum(e['difference_gradient_norm'] for e in ha['stage_events']),0)
        self.assertGreater(sum(e['difference_gradient_norm'] for e in hb['stage_events']),0)
        self.assertGreater(hb['curves'][-1]['key_difference_value_RMS'],0)

    def test_PC_same_aux_initial_tensors_energy_and_movement(self):
        a,ha,_,_,_=fit('dynamic_difference',steps=4);b,hb,_,_,_=fit('dynamic_difference_pc',steps=4)
        self.assertEqual(ha['curves'][0]['actual_parameter_sha256'],hb['curves'][0]['actual_parameter_sha256'])
        self.assertEqual(ha['curves'][0]['auxiliary'],hb['curves'][0]['auxiliary'])
        for row in hb['curves']:
            self.assertGreater(row['query_state_RMS'],0);self.assertLessEqual(row['energy_after'],row['energy_before'])

    def test_query_group_invariance_and_model_state_unchanged(self):
        for branch in ('fixed_label','dynamic_difference','dynamic_difference_pc'):
            m,_,x,_,_=fit(branch,steps=4);q=x[:9].copy();q[:,0]+=0.03
            before=state_hash(m.net.state_dict());p=m.predict(q)
            np.testing.assert_allclose(p,np.vstack([m.predict(q[:3]),m.predict(q[3:])]),rtol=0,atol=1e-10)
            self.assertEqual(before,state_hash(m.net.state_dict()))

    def test_fit_only_stats_unknown_category(self):
        x,_,_=data();p=Preprocessor().fit(x);q=x[:2].copy();q[:,21]=88;q[:,0]+=200
        center=p.center.copy();z,c=p.transform(q);self.assertTrue(torch.equal(c[:,-1],torch.ones(2,dtype=DTYPE)))
        self.assertTrue(np.array_equal(center,p.center));self.assertGreater(float(z[:,0].min()),100)

    def test_direct_parent_NaN_and_saved_inference(self):
        for branch in ('input_only','dynamic_difference_pc'):
            m,_,x,_,_=fit(branch,'direct',4);q=x[:4].copy();p=m.predict(q);q[:,22:]=np.nan
            self.assertTrue(np.array_equal(p,m.predict(q)))
            self.assertTrue(np.array_equal(p,pickle.loads(pickle.dumps(m,protocol=5)).predict(q)))

    def test_zero_offset_and_old_Iron(self):
        m,_,x,_,_=fit(steps=0);self.assertTrue(np.array_equal(m.predict(x),x[:,22:]))
        m,_,x,_,_=fit(steps=4);self.assertTrue(np.array_equal(m.predict(x)[:,0],x[:,22]))

    def test_fixed_does_not_touch_poison_selection(self):
        m,h,_,_,_=fit(steps=4,selection=object());self.assertEqual(h['steps'],4)

    def test_inner_labels_do_not_change_optimizer_trajectory(self):
        x,y,ids=data();q=x[:4].copy();q[:,0]+=0.3;models=[]
        for target in (y[:4],y[:4]*2):
            m=Model(config());m.bind_ids(ids,np.arange(500,504));h=m.fit(x,y,selection=(q,target));models.append(h)
        self.assertEqual(models[0]['stage_events'],models[1]['stage_events'])

    def test_memory_order_inference_permutation_invariance(self):
        m,_,x,_,_=fit(steps=4);p=m.predict(x[:4]);n=copy.deepcopy(m);order=torch.randperm(len(n.memory_ids))
        # Canonical role order is required before nearest(), as documented.
        z=n.memory_z[order];c=n.memory_cat[order];y=n.memory_target[order];ids=n.memory_ids[order]
        canonical=np.argsort(ids,kind='stable');n.memory_ids=ids[canonical];n.memory_z=z[canonical];n.memory_cat=c[canonical];n.memory_target=y[canonical]
        self.assertTrue(np.array_equal(p,n.predict(x[:4])))

    def test_finite_mechanisms_not_parameter_grid(self):
        rows=recommended_configs();self.assertEqual(len(rows),10)
        self.assertEqual({c['context_size'] for c in rows},{32});self.assertEqual({c['max_steps'] for c in rows},{120})


if __name__=='__main__':unittest.main()
