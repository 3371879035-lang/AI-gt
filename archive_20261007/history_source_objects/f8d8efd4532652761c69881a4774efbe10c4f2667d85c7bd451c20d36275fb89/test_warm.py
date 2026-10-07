import copy
import pickle
import unittest
import numpy as np
import torch
from warm_model import FieldExpert,create,recommended_configs


def tiny_checkpoint(seed=17):
    g=torch.Generator().manual_seed(seed);c,w=4,3
    random=lambda *shape:torch.randn(*shape,generator=g)*.08
    return dict(recipe=dict(backbone='additive',interaction_kind='product_augmented',mode='median_mae',width=w,depth=2,
         input_features=['air_volume','cold_air_press','hot_air_press'],pair_names=[['air_volume','cold_air_press']]),
         cols=[1],center=[0.,0.,0.],scale=[1.,1.,1.],state_dict={
           'log_center':torch.tensor([np.log(120)],dtype=torch.float32),
           'backbone.input_weight':random(c,w),'backbone.input_bias':random(c,w),
           'backbone.coordinate_weight':random(1,2,w),
           'backbone.pair_weight':random(1,2,w),'backbone.pair_bias':random(1,w),
           'backbone.weights.0':random(c,w,w),'backbone.biases.0':random(c,w),
           'median_head.weight':random(c,w,1),'median_head.bias':random(1)})


class SurgeryChecks(unittest.TestCase):
    def setUp(self):
        self.ck=tiny_checkpoint();self.cap=dict(experts=[tiny_checkpoint(s) for s in range(7)],parent_identity='tiny-no-real-data',audit_binding=dict(query_truth_present=False))
        g=np.random.default_rng(31);self.x=g.normal(size=(40,25));self.x[:,22:24]=[500,120];self.x[:,24]=120
        self.y=self.x[:,22:24].copy();self.y[:,1]+=1+.2*self.x[:,0]
        self.q=self.x[:5].copy();self.q[:,0]+=.12

    def model(self,kind='expand'):
        m=create(dict(method='warm_t2',kind=kind,max_steps=4));m.bind_capsule(self.cap);return m

    def test_expanded_arbitrary_inputs_exact_old_function(self):
        torch.manual_seed(1);old=FieldExpert(self.ck,'continue');new=FieldExpert(self.ck,'expand')
        a=torch.randn(23,3)*4
        self.assertTrue(torch.equal(old(a),new(a)))

    def test_hidden_block_exact_old_function(self):
        a=torch.randn(17,3)*6
        self.assertTrue(torch.equal(FieldExpert(self.ck,'continue')(a),FieldExpert(self.ck,'hidden_block')(a)))

    def test_new_cross_states_receive_updates(self):
        m=self.model();h=m.fit(self.x,self.y,fixed=2,seed=11)
        self.assertGreater(h['curves'][-1]['new_state_norm'],0)
        self.assertGreater(h['curves'][-1]['mean_expert_delta_RMS'],0)
        self.assertTrue(any(float(p.detach().abs().sum())>0 for e in m.models for p in e.fresh_to_old))

    def test_hidden_output_transform_trains(self):
        m=self.model('hidden_block');h=m.fit(self.x,self.y,fixed=2,seed=11)
        self.assertGreater(h['curves'][-1]['new_state_norm'],0)
        self.assertGreater(h['curves'][-1]['mean_expert_delta_RMS'],0)

    def test_control_has_no_new_state_parameters(self):
        e=FieldExpert(self.ck,'continue');self.assertEqual(e.new_state_norm(),0)
        self.assertFalse(any('fresh' in n or 'block_' in n for n,_ in e.named_parameters()))

    def test_zero_checkpoint_exact_actual_parent_pair(self):
        for k in ('continue','expand','hidden_block'):
            m=self.model(k);m.fit(self.x,self.y,fixed=0,seed=11)
            np.testing.assert_array_equal(m.predict(self.q),self.q[:,22:24])

    def test_iron_stays_exact(self):
        m=self.model();m.fit(self.x,self.y,fixed=2,seed=11)
        np.testing.assert_array_equal(m.predict(self.q)[:,0],self.q[:,22])

    def test_seven_network_delta_formula_rounding(self):
        m=self.model();m.fit(self.x,self.y,fixed=2,seed=11)
        d=m._inference_delta(self.q);p=m.predict(self.q)
        for row in range(len(p)):
            shift=float(f'{self.q[row,24]+.25*d[row,6]+.25*d[row,1]:.10f}')-float(f'{self.q[row,24]:.10f}')
            expected=self.q[row,23]+shift-.25*(d[row,0]+d[row,1])+.5*d[row,:6].mean()
            self.assertAlmostEqual(p[row,1],expected,12)

    def test_fixed_never_touches_selection(self):
        class Poison:
            def __iter__(self):raise AssertionError('Query labels accessed')
        a=self.model();b=self.model();a.fit(self.x,self.y,fixed=2,seed=11,selection=Poison());b.fit(self.x,self.y,fixed=2,seed=11)
        np.testing.assert_array_equal(a.predict(self.q),b.predict(self.q))

    def test_selection_does_not_train_model(self):
        a=self.model();b=self.model();a.fit(self.x,self.y,selection=(self.q,self.y[:5]),seed=11)
        b.fit(self.x,self.y,selection=(self.q,self.y[:5]*1.1),seed=11)
        self.assertEqual(a.cfg,b.cfg)
        # All FIT checkpoints remain exact despite different selection/restores.
        for ac,bc in zip(a.fit(self.x,self.y,fixed=4,seed=11)['curves'],b.fit(self.x,self.y,fixed=4,seed=11)['curves']):
            self.assertEqual(ac,bc)

    def test_capsule_rejects_truth_or_extra_field(self):
        bad=copy.deepcopy(self.cap);bad['query_y']=[1]
        with self.assertRaises(ValueError):self.model().bind_capsule(bad)
        bad=copy.deepcopy(self.cap);bad['audit_binding']['query_truth_present']=True
        with self.assertRaises(ValueError):self.model().bind_capsule(bad)

    def test_reference_frozen_and_not_modified(self):
        m=self.model();m.fit(self.x,self.y,fixed=2,seed=11)
        self.assertTrue(all(not p.requires_grad for p in m.references.parameters()))
        self.assertTrue(torch.equal(m.references[0].par('median_head.weight'),self.cap['experts'][0]['state_dict']['median_head.weight']))

    def test_save_load_exact_finite_and_positive(self):
        m=self.model();m.fit(self.x,self.y,fixed=2,seed=11);p=m.predict(self.q)
        np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(m,protocol=5)).predict(self.q))
        self.assertTrue(np.isfinite(p).all() and np.all(p>0))

    def test_same_seed_optimizer_replay(self):
        a=self.model('hidden_block');b=self.model('hidden_block')
        ha=a.fit(self.x,self.y,fixed=2,seed=11);hb=b.fit(self.x,self.y,fixed=2,seed=11)
        self.assertEqual(ha,hb);np.testing.assert_array_equal(a.predict(self.q),b.predict(self.q))


if __name__=='__main__':unittest.main()
