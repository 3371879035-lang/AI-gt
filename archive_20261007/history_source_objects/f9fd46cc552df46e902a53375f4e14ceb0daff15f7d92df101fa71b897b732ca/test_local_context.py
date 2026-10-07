import itertools,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from local_context_model import DEFAULT,DOMAINS,LocalModel,optimize
from test_pair import fixture

class LocalContextChecks(unittest.TestCase):
    def test_query_labels_features_physically_do_not_train(self):
        d=fixture();a=LocalModel(DEFAULT,d,22);optimize(a,2,seed=22)
        d['query_y'][:]=1e9;d['query_x'][:]=1e9;b=LocalModel(DEFAULT,d,22);optimize(b,2,seed=22)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
    def test_all_twelve_graphs_finite_saved_replay(self):
        d=fixture()
        for vals in itertools.product(*DOMAINS.values()):
            g=dict(zip(DOMAINS,vals));m=LocalModel(g,d,22);optimize(m,2,seed=22);m.mix=1.
            a=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'m.pkl';m.save(p);np.testing.assert_array_equal(a,LocalModel.load(p).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
    def test_nested_context_overlap_rejected(self):
        d=fixture();d['e0_memory_ids'][0]=d['e0_query_ids'][0]
        with self.assertRaises(ValueError):LocalModel(DEFAULT,d,22)
    def test_single_query_independent_of_other_query_batch(self):
        d=fixture();m=LocalModel(DEFAULT,d,22);optimize(m,2,seed=22)
        a=m.correction(d['query_x'],d['query_parent'],d['query_parts']);b=m.correction(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1])
        np.testing.assert_allclose(a[:1],b,atol=2e-5,rtol=0)
    def test_time_origin_predictions_ignore_teacher_inputs(self):
        d=fixture();m=LocalModel(DEFAULT,d,22);optimize(m,2,seed=22)
        p=d['query_parent'];a=p+m.correction(d['query_x'],p,d['query_parts']);b=p+1e6+m.correction(d['query_x'],p+1e6,d['query_parts']+1e6)
        np.testing.assert_allclose(a,b,atol=1e-5,rtol=0)
    def test_fit_memory_labels_actually_affect_context(self):
        d=fixture();m=LocalModel(DEFAULT,d,22);a=m.correction(d['query_x'],d['query_parent'],d['query_parts'])
        m.full_memory[1][:]+=2;b=m.correction(d['query_x'],d['query_parent'],d['query_parts'])
        self.assertGreater(float(np.max(np.abs(a-b))),.01)
    def test_local_posterior_metric_receives_real_gradient(self):
        d=fixture();m=LocalModel(dict(DEFAULT,family='local_posterior'),d,22);q,s,qr,sr,ix=m.episode_tensors[0]
        out,*_=m.net(q[:3],s[ix[:3]],sr[ix[:3]],True,torch.Generator().manual_seed(4));(out-qr[:3]).square().mean().backward()
        self.assertGreater(float(m.net.metric.grad.norm()),0)

if __name__=='__main__':unittest.main(verbosity=2)
