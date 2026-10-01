import unittest,tempfile,itertools
from pathlib import Path
import numpy as np
import torch
from support_adaptation_model import DEFAULT,DOMAINS,SupportModel,optimize
from test_pair import fixture
class Checks(unittest.TestCase):
    def test_support_updates_reduce_energy_and_query_is_not_used(self):
        d=fixture();m=SupportModel(DEFAULT,d,22);q,s,qr,sr,ix=m.episode_tensors[0]
        out,rec,pc,before,after,step=m.net(q[:3],s[ix[:3]],sr[ix[:3]])
        self.assertGreater(float(step),0);self.assertLess(float(after),float(before))
    def test_query_fields_do_not_train(self):
        d=fixture();a=SupportModel(DEFAULT,d,22);optimize(a,3,seed=22)
        d['query_y'][:]=1e9;d['query_x'][:]=1e9;b=SupportModel(DEFAULT,d,22);optimize(b,3,seed=22)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
    def test_all_eight_saved_replay_and_global_weights_immutable(self):
        d=fixture()
        for vals in itertools.product(*DOMAINS.values()):
            g=dict(zip(DOMAINS,vals));m=SupportModel(g,d,22);optimize(m,2,seed=22);m.mix=1
            weights={k:v.clone() for k,v in m.net.state_dict().items()};args=[d['query_'+k] for k in ('x','parent','parts','ids')];a=m.predict(*args)
            self.assertTrue(np.isfinite(a).all())
            for k,v in weights.items():torch.testing.assert_close(v,m.net.state_dict()[k],rtol=0,atol=0)
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'m.pkl';m.save(p);np.testing.assert_array_equal(a,SupportModel.load(p).predict(*args))
    def test_adaptation_sees_support_labels_fixed_head_does_not(self):
        d=fixture();args=[d['query_'+k] for k in ('x','parent','parts')]
        for mode in DOMAINS['adaptation']:
            m=SupportModel(dict(DEFAULT,adaptation=mode),d,22);a=m.correction(*args);m.full_memory[1][:]+=5;b=m.correction(*args)
            if mode=='fixed':np.testing.assert_array_equal(a,b)
            else:self.assertGreater(float(np.max(np.abs(a-b))),.001)
    def test_meta_gradient_reaches_initializer_and_encoder(self):
        d=fixture();m=SupportModel(DEFAULT,d,22);q,s,qr,sr,ix=m.episode_tensors[0]
        out,*_=m.net(q[:3],s[ix[:3]],sr[ix[:3]],True,torch.Generator().manual_seed(4));(out-qr[:3]).square().mean().backward()
        self.assertGreater(float(m.net.theta.grad.norm()),0);self.assertGreater(float(m.net.projection.weight.grad.norm()),0)
    def test_identity_isolation_and_batch_independence(self):
        d=fixture();m=SupportModel(DEFAULT,d,22)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])
        a=m.correction(d['query_x'],d['query_parent'],d['query_parts']);b=m.correction(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1]);np.testing.assert_allclose(a[:1],b,atol=1e-5,rtol=0)
if __name__=='__main__':unittest.main(verbosity=2)
