import sys,pickle,unittest
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from grande_model import DTYPE,HardmaxSTE,RoundSTE,hard_probability,Net,Preprocessor,Model,recommended_configs,state_hash

def data():
    rng=np.random.default_rng(713);x=rng.normal(size=(36,24));x[:,21]=np.arange(36)%3
    x[:,22]=180+2*x[:,0];x[:,23]=125+x[:,1]
    y=np.column_stack([x[:,22]+3*x[:,2],x[:,23]+2*(x[:,0]>0)-x[:,3]])
    q=x[:5].copy();q[:,0]+=.123;return x,y,q

def config(origin='time',mechanism='learned_leaf'):
    return next(c for c in recommended_configs() if c['origin']==origin and c['mechanism']==mechanism)

def fit(c=None,steps=4):
    x,y,q=data();m=Model(c or config());m.bind_ids(np.arange(len(x)),np.arange(100,105))
    h=m.fit(x,y,fixed=steps,selection=object(),seed=424);return m,h,x,y,q

class Checks(unittest.TestCase):
    def test_exact_hard_and_declared_gradient(self):
        a=torch.tensor([-.7,0.,1.1],dtype=DTYPE,requires_grad=True);p=hard_probability(a)
        self.assertTrue(torch.equal(p,torch.tensor([0.,0.,1.],dtype=DTYPE)))
        p.sum().backward();torch.testing.assert_close(a.grad,.5/(1+a.detach().abs()).square(),rtol=1e-12,atol=1e-12)
    def test_selector_chain_rule(self):
        logits=torch.tensor([.3,-.2,.1],dtype=DTYPE,requires_grad=True)
        contrasts=torch.tensor([.7,-.4,.2],dtype=DTYPE)
        soft=logits.softmax(-1);selector=HardmaxSTE.apply(soft);z=(selector*contrasts).sum()
        out=hard_probability(z);out.backward()
        expected=.5/(1+z.detach().abs()).square()*soft.detach()*(contrasts-(soft.detach()*contrasts).sum())
        torch.testing.assert_close(logits.grad,expected,rtol=1e-12,atol=1e-12)
        self.assertTrue(torch.equal(selector,torch.tensor([1.,0.,0.],dtype=DTYPE)))
    def test_path_scalar_equivalence_mass(self):
        x,_,_=data();z=Preprocessor().fit(x).transform(x);torch.manual_seed(29);net=Net(z,2,trees=4,depth=3)
        paths=net.paths(z,True)
        self.assertTrue(torch.equal(paths.sum(-1),torch.ones(len(x),4,dtype=DTYPE)))
        self.assertTrue(bool(((paths==0)|(paths==1)).all()))
        for row in range(len(x)):
            for tree in range(4):
                node=0;leaf=0
                for _ in range(3):
                    feature=int(net.feature_logits[tree,node].argmax());right=int(z[row,feature]>=net.thresholds[tree,node,feature])
                    leaf=2*leaf+right;node=2*node+1+right
                self.assertEqual(int(paths[row,tree].argmax()),leaf)
    def test_same_initial_function_tensors_budget(self):
        runs=[fit(config('time',mechanism),4) for mechanism in ('fixed_uniform','learned_uniform','learned_global','learned_leaf')]
        self.assertEqual(len({h['curves'][0]['actual_parameter_sha256'] for m,h,*_ in runs}),1)
        for m,h,x,y,q in runs:self.assertEqual(len(h['stage_events']),4);self.assertTrue(h['curves'][0]['reference_unchanged'])
    def test_fixed_and_learned_routing_movement(self):
        fixed,h,*_=fit(config('time','fixed_uniform'),4);learned,k,*_=fit(config('time','learned_uniform'),4)
        self.assertEqual(h['curves'][-1]['threshold_RMS_movement'],0.)
        self.assertEqual(sum(e['feature_gradient_norm'] for e in h['stage_events']),0.)
        self.assertGreater(k['curves'][-1]['threshold_RMS_movement'],0.)
        self.assertGreater(sum(e['feature_gradient_norm'] for e in k['stage_events']),0.)
        self.assertGreater(sum(e['response_gradient_norm'] for e in h['stage_events']),0.)
    def test_learned_weights_really_update(self):
        _,g,*_=fit(config('time','learned_global'),4);_,l,*_=fit(config('time','learned_leaf'),4)
        self.assertGreater(g['curves'][-1]['global_weight_RMS_movement'],0.)
        self.assertGreater(l['curves'][-1]['leaf_weight_RMS_movement'],0.)
    def test_frozen_reference_and_zero_parent(self):
        m,h,x,y,q=fit(steps=0)
        self.assertTrue(np.array_equal(m.predict(q),q[:,22:]))
        m,h,*_=fit(steps=4);self.assertTrue(all(e['reference_unchanged'] for e in h['stage_events']))
    def test_old_iron_exact(self):
        m,h,x,y,q=fit();self.assertTrue(np.array_equal(m.predict(q)[:,0],q[:,22]))
    def test_direct_parent_nan_blindness(self):
        m,h,x,y,q=fit(config('direct'),4);blind=q.copy();blind[:,22:]=np.nan
        self.assertTrue(np.array_equal(m.predict(q),m.predict(blind)))
        changed=x.copy();changed[:,22:]=np.nan;n=Model(config('direct'));n.bind_ids(np.arange(len(x)),np.arange(100,105));n.fit(changed,y,fixed=4,selection=object(),seed=424)
        self.assertTrue(np.array_equal(m.predict(q),n.predict(q)))
    def test_fixed_selection_not_read(self):
        m,h,x,y,q=fit();n=Model(config());n.bind_ids(np.arange(len(x)),np.arange(100,105));n.fit(x,y,selection=(None,None),fixed=4,seed=424)
        self.assertTrue(np.array_equal(m.predict(q),n.predict(q)))
    def test_query_group_and_save_load(self):
        m,h,x,y,q=fit();p=m.predict(q)
        self.assertTrue(np.array_equal(p,m.predict(q[::-1])[::-1]))
        self.assertTrue(np.array_equal(p,np.concatenate([m.predict(q[:2]),m.predict(q[2:])])) )
        self.assertTrue(np.array_equal(p,pickle.loads(pickle.dumps(m)).predict(q)))
    def test_fit_only_normalization_category(self):
        x,y,q=data();pre=Preprocessor().fit(x);digest=pre.digest();z=pre.transform(q)
        q[:,0]=1e10;q[:,21]=19;pre.transform(q);self.assertEqual(pre.digest(),digest)
        self.assertEqual(float(pre.transform(q)[:,-1].sum()),5.)
        np.testing.assert_array_equal(pre.center,x[:,:21].mean(0))
    def test_ids_required_disjoint_unique(self):
        x,y,q=data()
        with self.assertRaises(ValueError):Model(config()).fit(x,y,fixed=0)
        with self.assertRaises(ValueError):Model(config()).bind_ids(np.arange(36),np.arange(5))
        with self.assertRaises(ValueError):Model(config()).bind_ids(np.zeros(36),np.arange(100,105))
    def test_target_shape_roles_and_legal_parent(self):
        m,h,x,y,q=fit();q[:,23]=np.nan
        with self.assertRaises(ValueError):m.predict(q)
        with self.assertRaises(ValueError):Preprocessor().fit(np.zeros((5,22)))

if __name__=='__main__':unittest.main(verbosity=1)
