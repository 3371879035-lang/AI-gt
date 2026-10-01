import itertools,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from channel_context_model import ChannelModel,DOMAINS,DEFAULT,optimize
from local_context_model import LocalModel
from test_pair import fixture as base

def fixture():
    d=base();rng=np.random.default_rng(123);d['signature_names']=np.array([str(i) for i in range(25)])
    for prefix in ('fit','aug','query','e0_query','e0_memory','e1_query','e1_memory','e2_query','e2_memory'):d[prefix+'_signature']=rng.normal(size=(len(d[prefix+'_ids']),25))
    return d

class Checks(unittest.TestCase):
    def test_raw_exact_prior_all_family_targets(self):
        d=fixture()
        for family,target in itertools.product(DOMAINS['family'],DOMAINS['target']):
            a=LocalModel(dict(family=family,target=target,pc=True),d,22);b=ChannelModel(dict(family=family,target=target,view='raw'),d,22)
            optimize(a,3,seed=22);optimize(b,3,seed=22)
            for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
            np.testing.assert_array_equal(a.correction(d['query_x'],d['query_parent'],d['query_parts']),b.correction(d['query_x'],d['query_parent'],d['query_parts'],signature=d['query_signature']))
    def test_query_fields_do_not_train_or_normalize(self):
        d=fixture();a=ChannelModel(DEFAULT,d,22);optimize(a,3,seed=22)
        for k in ('query_x','query_y','query_signature'):d[k][:]=1e9
        b=ChannelModel(DEFAULT,d,22);optimize(b,3,seed=22)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
        np.testing.assert_array_equal(a.signature_center,b.signature_center)
    def test_all_eight_saved_replay(self):
        d=fixture()
        for vals in itertools.product(*DOMAINS.values()):
            g=dict(zip(DOMAINS,vals));m=ChannelModel(g,d,22);optimize(m,2,seed=22);m.mix=1
            args=[d['query_'+k] for k in ('x','parent','parts','ids','signature')];a=m.predict(*args);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'m.pkl';m.save(p);np.testing.assert_array_equal(a,ChannelModel.load(p).predict(*args))
    def test_semantic_and_identity_boundaries(self):
        d=fixture();d['signature_names'][1]=d['signature_names'][0]
        with self.assertRaises(ValueError):ChannelModel(DEFAULT,d,22)
        d=fixture();d['e0_memory_ids'][0]=d['e0_query_ids'][0]
        with self.assertRaises(ValueError):ChannelModel(DEFAULT,d,22)
        d=fixture();m=ChannelModel(DEFAULT,d,22)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1],d['query_signature'][:1])
    def test_signature_reaches_network_and_gradient(self):
        d=fixture();m=ChannelModel(DEFAULT,d,22);q,s,qr,sr,ix=m.episode_tensors[0]
        out,*_=m.net(q[:3],s[ix[:3]],sr[ix[:3]],True,torch.Generator().manual_seed(4));(out-qr[:3]).square().mean().backward()
        self.assertGreater(float(m.net.channel_metric.grad.norm()),0)
        self.assertEqual(q.shape[1],57)

if __name__=='__main__':unittest.main(verbosity=2)
