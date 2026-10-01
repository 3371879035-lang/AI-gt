import itertools,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from local_context_model import LocalModel,optimize as local_opt
from sensitivity_context_model import DEFAULT,DOMAINS,SensitivityModel,optimize,selection
from test_pair import fixture as base_fixture

def fixture():
    d=base_fixture();rng=np.random.default_rng(12)
    for prefix in ('fit','aug','query','e0_query','e0_memory','e1_query','e1_memory','e2_query','e2_memory'):d[prefix+'_sensitivity']=rng.normal(size=(len(d[prefix+'_ids']),22))
    return d
class SensitivityChecks(unittest.TestCase):
    def test_uniform_replays_actual_previous_operator(self):
        d=fixture();g=dict(DEFAULT,geometry='uniform');a=SensitivityModel(g,d,22);b=LocalModel(dict(family=g['family'],target=g['target'],pc=True),d,22)
        optimize(a,3,seed=22);local_opt(b,3,seed=22)
        for k,v in b.net.state_dict().items():torch.testing.assert_close(v,a.net.state_dict()[k],rtol=0,atol=0)
        np.testing.assert_array_equal(a.correction(d['query_x'],d['query_parent'],d['query_parts'],sensitivity=d['query_sensitivity']),b.correction(d['query_x'],d['query_parent'],d['query_parts']))
    def test_query_label_and_sensitivity_do_not_train(self):
        d=fixture();a=SensitivityModel(DEFAULT,d,22);optimize(a,2,seed=22);d['query_y'][:]=1e9;d['query_sensitivity'][:]=1e9;b=SensitivityModel(DEFAULT,d,22);optimize(b,2,seed=22)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
    def test_all_eight_graphs_replay(self):
        d=fixture()
        for vals in itertools.product(*DOMAINS.values()):
            g=dict(zip(DOMAINS,vals));m=SensitivityModel(g,d,22);optimize(m,2,seed=22);m.mix=1.;args=[d['query_'+k] for k in ('x','parent','parts','ids','sensitivity')];a=m.predict(*args);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'m.pkl';m.save(p);np.testing.assert_array_equal(a,m.load(p).predict(*args))
    def test_zero_gradient_finite_uniform_fallback(self):
        d=fixture();g=dict(DEFAULT);m=SensitivityModel(g,d,22);m.full_sensitivity[:]=0;args=[d['query_'+k] for k in ('x','parent','parts')]
        self.assertTrue(np.isfinite(m.correction(*args,sensitivity=np.zeros_like(d['query_sensitivity']))).all())

if __name__=='__main__':unittest.main(verbosity=2)
