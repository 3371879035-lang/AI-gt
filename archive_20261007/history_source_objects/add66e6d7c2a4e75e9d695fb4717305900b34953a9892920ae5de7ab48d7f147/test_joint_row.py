import unittest,itertools,tempfile
from pathlib import Path
import numpy as np
import torch
from joint_row_model import DEFAULT,DOMAINS,JointRowModel,optimize
from test_pair import fixture
class Checks(unittest.TestCase):
    def test_query_label_slot_zero_and_exposure_only_support(self):
        d=fixture();m=JointRowModel(DEFAULT,d,22);q,s,qr,sr,ix=m.episode_tensors[0];r=sr[ix[:3]]
        slots=m.net.label_slots(r);torch.testing.assert_close(slots[:,0],torch.zeros(3),rtol=0,atol=0);torch.testing.assert_close(slots[:,1:],r,rtol=0,atol=0)
    def test_query_fields_cannot_train(self):
        d=fixture();a=JointRowModel(DEFAULT,d,22);optimize(a,3,seed=22);d['query_y'][:]=1e9;d['query_x'][:]=1e9;b=JointRowModel(DEFAULT,d,22);optimize(b,3,seed=22)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
    def test_all_eight_replay(self):
        d=fixture()
        for vals in itertools.product(*DOMAINS.values()):
            m=JointRowModel(dict(zip(DOMAINS,vals)),d,22);optimize(m,2,seed=22);m.mix=1.;args=[d['query_'+k] for k in ('x','parent','parts','ids')];a=m.predict(*args);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'m.pkl';m.save(p);np.testing.assert_array_equal(a,JointRowModel.load(p).predict(*args))
    def test_topologies_have_same_weights_at_initialization(self):
        d=fixture();a=JointRowModel(DEFAULT,d,22);b=JointRowModel(dict(DEFAULT,row_program='query_only'),d,22)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
    def test_support_permutation_invariance_and_label_effect(self):
        d=fixture();m=JointRowModel(DEFAULT,d,22);optimize(m,3,seed=22);q,s,qr,sr,ix=m.episode_tensors[0];m.net.eval();ss=s[ix[:3]];rr=sr[ix[:3]];perm=torch.randperm(ss.shape[1]);a=m.net(q[:3],ss,rr)[0];b=m.net(q[:3],ss[:,perm],rr[:,perm])[0]
        torch.testing.assert_close(a,b,rtol=0,atol=1e-5);c=m.net(q[:3],ss,rr+2)[0];self.assertGreater(float((a-c).abs().max().detach()),1e-6)
    def test_identity_and_batch_independence(self):
        d=fixture();m=JointRowModel(DEFAULT,d,22);optimize(m,3,seed=22)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])
        a=m.correction(d['query_x'],d['query_parent'],d['query_parts']);b=m.correction(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1]);np.testing.assert_allclose(a[:1],b,atol=1e-5,rtol=0)
if __name__=='__main__':unittest.main(verbosity=2)
