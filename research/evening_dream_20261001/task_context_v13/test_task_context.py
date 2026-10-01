import itertools,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from local_context_model import LocalModel,optimize as local_opt
from task_context_model import DEFAULT,DOMAINS,TaskModel,optimize
from test_pair import fixture

class TaskChecks(unittest.TestCase):
    def test_held_feature_absent_query_support_inputs(self):
        d=fixture();m=TaskModel(DEFAULT,d,22);q,s,y,r=m.feature_episode(0,3,torch.tensor([0,1,2]))
        self.assertTrue((q[:,3]==0).all() and (s[:,:,3]==0).all());self.assertTrue((q[:,22:]==0).all() and (s[:,:,22:]==0).all())
    def test_no_task_control_exactly_reproduces_local_v12(self):
        d=fixture();g=dict(DEFAULT,schedule='none');a=TaskModel(g,d,22);b=LocalModel(dict(family=g['family'],target=g['target'],pc=True),d,22)
        optimize(a,3,seed=22);local_opt(b,3,seed=22)
        for k,v in b.net.state_dict().items():torch.testing.assert_close(v,a.net.state_dict()[k],rtol=0,atol=0)
        np.testing.assert_array_equal(a.correction(d['query_x'],d['query_parent'],d['query_parts']),b.correction(d['query_x'],d['query_parent'],d['query_parts']))
    def test_query_perturbation_cannot_train(self):
        d=fixture();a=TaskModel(DEFAULT,d,22);optimize(a,2,seed=22);d['query_x'][:]=1e9;d['query_y'][:]=1e9;b=TaskModel(DEFAULT,d,22);optimize(b,2,seed=22)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
    def test_all_twelve_graphs_finite_saved_replay(self):
        d=fixture()
        for vals in itertools.product(*DOMAINS.values()):
            g=dict(zip(DOMAINS,vals));m=TaskModel(g,d,22);optimize(m,2,seed=22);m.mix=1.
            a=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'m.pkl';m.save(p);np.testing.assert_array_equal(a,TaskModel.load(p).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
    def test_feature_task_retrieval_ignores_target_value(self):
        d=fixture();m=TaskModel(DEFAULT,d,22);rows=torch.tensor([0,1,2]);q,s,_,_=m.feature_episode(0,4,rows)
        m.episode_tensors[0][0][:,4]+=1e6;m.episode_tensors[0][1][:,4]-=1e6;qq,ss,_,_=m.feature_episode(0,4,rows)
        torch.testing.assert_close(q,qq,rtol=0,atol=0);torch.testing.assert_close(s,ss,rtol=0,atol=0)

if __name__=='__main__':unittest.main(verbosity=2)
