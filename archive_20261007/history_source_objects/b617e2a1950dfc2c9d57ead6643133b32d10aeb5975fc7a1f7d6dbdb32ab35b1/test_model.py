import unittest,pickle
import numpy as np
from model import Model,roles,train_representation,estimate,features,recommended_configs,state_hash

def data(n=40):
    rng=np.random.default_rng(92);x=rng.normal(size=(n,24));x[:,21]=np.arange(n)%2
    x[:,22]=100+2*x[:,0];x[:,23]=125+3*x[:,1]
    y=x[:,22:24]+np.column_stack([np.sin(x[:,2]),2*np.sin(x[:,3])])
    return x,y,np.arange(100,100+n)

def fit(mode='disjoint_estimate',origin='time',selection=None):
    x,y,ids=data()
    c=next(dict(c) for c in recommended_configs() if c['origin']==origin and c['mechanism']==mode)
    c.update(max_steps=3,checkpoints=[0,1,3]);m=Model(c);m.bind_ids(ids,np.arange(700,705))
    return m,m.fit(x,y,fixed=3,selection=selection),x,y,ids

class Checks(unittest.TestCase):
    def test_roles_disjoint_equal_and_label_free(self):
        x,y,ids=data();a,e=roles(ids,19);self.assertFalse(set(ids[a])&set(ids[e]));self.assertEqual(len(a),len(e))
        ix=np.random.default_rng(19).permutation(len(ids));a2,e2=roles(ids[ix],19)
        np.testing.assert_array_equal(ids[a],ids[ix][a2]);np.testing.assert_array_equal(ids[e],ids[ix][e2])
    def test_other_role_labels_cannot_move_A_encoder_or_normalization(self):
        x,y,ids=data();a,e=roles(ids,19)
        r1=train_representation(x[a],y[a],19,3);y[e]*=2
        r2=train_representation(x[a],y[a],19,3)
        self.assertEqual(state_hash(r1['net'].state_dict()),state_hash(r2['net'].state_dict()))
        self.assertEqual(r1['pre'].digest(),r2['pre'].digest());np.testing.assert_array_equal(r1['unit'],r2['unit'])
    def test_same_actual_encoder_different_estimation_roles(self):
        a,ha,x,y,ids=fit('self_estimate');b,hb,*_=fit()
        for c,d in zip(ha['curves'],hb['curves']):
            self.assertEqual(c['representation_state_hashes'],d['representation_state_hashes'])
        self.assertEqual(ha['stage_events'],hb['stage_events'])
        self.assertFalse(np.array_equal(a.predict(x),b.predict(x)))
    def test_direct_ignores_parent(self):
        m,h,x,*_=fit(origin='direct');p=m.predict(x[:5]);x[:5,22:]=np.nan
        np.testing.assert_array_equal(p,m.predict(x[:5]))
    def test_time_zero_and_oldIron(self):
        m,h,x,*_=fit();np.testing.assert_array_equal(m.predict(x)[:,0],x[:,22])
        m.steps=0;np.testing.assert_array_equal(m.predict(x),x[:,22:24])
    def test_query_batch_and_pickle(self):
        m,h,x,*_=fit(origin='dual')
        np.testing.assert_allclose(m.predict(x[:5]),np.concatenate([m.predict(x[:2]),m.predict(x[2:5])]),rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(m.predict(x),pickle.loads(pickle.dumps(m)).predict(x))
    def test_fixed_ignores_selection_and_source_updates(self):
        m,h,x,*_=fit(selection=(object(),object()));m2,h2,*_=fit()
        self.assertEqual(h['stage_events'],h2['stage_events']);np.testing.assert_array_equal(m.predict(x),m2.predict(x))
        self.assertGreater(sum(s['gradient_norm'] for s in h['stage_events']),0)
        self.assertNotEqual(h['curves'][0]['representation_state_hashes'],h['curves'][-1]['representation_state_hashes'])

if __name__=='__main__':unittest.main()
