import itertools,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from drift_model import DEFAULT,DOMAINS,DriftModel,teacher_slope,optimize


def fixture():
    r=np.random.default_rng(12);n=18;q=4;x=r.normal(size=(n,22));y=125+r.normal(size=n);p=y+r.normal(size=n)
    d={'fit_x':x,'fit_y':y,'fit_parent':p,'fit_parts':p[:,None]+r.normal(size=(n,8)),
       'fit_ids':np.arange(n).astype(str),'fit_sizes':np.full(n,12.),'query_x':r.normal(size=(q,22)),
       'query_y':125+r.normal(size=q),'query_parent':125+r.normal(size=q),'query_parts':125+r.normal(size=(q,8)),
       'query_ids':np.arange(100,100+q).astype(str)}
    for k in ('x','y','parent','parts','ids','sizes'):d['aug_'+k]=np.concatenate([d['fit_'+k]]*3)
    d['aug_sizes']=np.r_[np.full(n,12.),np.full(n,9.),np.full(n,14.)]
    rho=np.sqrt(n/d['aug_sizes']);d['aug_parent']=np.tile(p,3)+.7*rho
    return d


class DriftChecks(unittest.TestCase):
    def test_exact_teacher_size_law_and_common_shift_cancellation(self):
        sizes=np.r_[np.full(4,9.),np.full(4,12.),np.full(4,15.)];total=18
        slopes=np.array([1.,-2.,.5,3.]);rho=np.sqrt(total/sizes)
        parents=np.tile(np.array([100.,110.,120.,130.]),3)+np.tile(slopes,3)*rho
        np.testing.assert_allclose(teacher_slope(parents,sizes,total),slopes,atol=1e-12)
        np.testing.assert_allclose(teacher_slope(parents+np.tile(np.array([2.,-4.,1.,3.]),3),sizes,total),slopes,atol=1e-12)

    def test_teacher_difference_training_does_not_use_truth(self):
        d=fixture();g=dict(DEFAULT,pc=True);a=DriftModel(g,d,72);optimize(a,2,seed=72)
        d['fit_y']=np.linspace(-1e6,1e6,len(d['fit_y']));d['aug_y']=np.tile(d['fit_y'],3)
        d['query_y'][:]=1e9;d['query_x'][:]=-1e9
        b=DriftModel(g,d,72);optimize(b,2,seed=72)
        np.testing.assert_array_equal(a.tx,b.tx);np.testing.assert_array_equal(a.ty,b.ty)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)

    def test_truth_control_uses_only_fit_truth(self):
        d=fixture();g=dict(DEFAULT,supervision='truth_residual');a=DriftModel(g,d,72)
        d['query_y'][:]=1e9;b=DriftModel(g,d,72);np.testing.assert_array_equal(a.ty,b.ty)
        d['fit_y']=d['fit_y']+2;d['aug_y']=np.tile(d['fit_y'],3);c=DriftModel(g,d,72)
        self.assertFalse(np.array_equal(a.ty,c.ty))

    def test_all_declared_structures_train_and_replay(self):
        for family,inp,supervision,pc in itertools.product(*DOMAINS.values()):
            d=fixture();g={'family':family,'input':inp,'supervision':supervision,'pc':pc}
            m=DriftModel(g,d,73);optimize(m,2,seed=73);m.mix=1.
            a=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'m.pkl';m.save(path)
                np.testing.assert_array_equal(a,DriftModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))

    def test_equal_teacher_sizes_rejected(self):
        with self.assertRaises(ValueError):teacher_slope(np.arange(12.),np.full(12,8.),12)

    def test_query_identity_and_pairing_rejected(self):
        d=fixture();m=DriftModel(DEFAULT,d,73)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])
        d['aug_ids'][18]='unaligned'
        with self.assertRaises(ValueError):DriftModel(DEFAULT,d,73)


if __name__=='__main__':unittest.main(verbosity=2)
