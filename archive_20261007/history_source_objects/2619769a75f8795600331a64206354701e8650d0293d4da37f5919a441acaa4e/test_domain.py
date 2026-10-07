import itertools,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from domain_model import DEFAULT,DOMAINS,DomainModel,optimize,Reverse

def fixture():
    r=np.random.default_rng(11);n=12;q=3;x=r.normal(size=(n,22));y=125+r.normal(size=n);p=y+r.normal(size=n)
    d=dict(fit_x=x,fit_y=y,fit_parent=p,fit_parts=p[:,None]+r.normal(size=(n,8)),fit_ids=np.arange(n).astype(str),fit_sizes=np.full(n,8.),query_x=r.normal(size=(q,22)),query_parent=125+r.normal(size=q),query_parts=125+r.normal(size=(q,8)),query_ids=np.arange(50,50+q).astype(str))
    for k in ('x','y','parent','parts','ids','sizes'):d['aug_'+k]=np.concatenate([d['fit_'+k]]*3)
    d['aug_sizes']=np.r_[np.full(n,8.),np.full(n,6.),np.full(n,9.)];return d

class DomainChecks(unittest.TestCase):
    def test_gradient_reversal_has_correct_sign(self):
        x=torch.tensor([1.,2.],requires_grad=True);w=torch.tensor([3.,-4.]);(Reverse.apply(x)*w).sum().backward();torch.testing.assert_close(x.grad,-w)
    def test_detached_control_blocks_encoder_domain_gradient(self):
        m=DomainModel(dict(DEFAULT,adversary='detached_control',pc=False),fixture(),21);_,_,_,_,z=m.net.outputs(m.tx,m.level,True);z.sum().backward()
        self.assertTrue(all(p.grad is None for n,p in m.net.named_parameters() if not n.startswith('discriminator')))
    def test_query_cannot_change_optimizer_and_stats(self):
        d=fixture();a=DomainModel(DEFAULT,d,21);optimize(a,2,seed=21)
        d['query_x'][:]=1e9;d['query_y']=np.full(3,1e9);b=DomainModel(DEFAULT,d,21);optimize(b,2,seed=21)
        np.testing.assert_array_equal(a.center,b.center)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],atol=0,rtol=0)
    def test_discriminator_is_not_prediction(self):
        d=fixture();m=DomainModel(DEFAULT,d,21);optimize(m,2,seed=21);a=m.correction(d['query_x'],d['query_parent'],d['query_parts'])
        with torch.no_grad():
            for p in m.net.discriminator.parameters():p.add_(1000)
        np.testing.assert_array_equal(a,m.correction(d['query_x'],d['query_parent'],d['query_parts']))
    def test_all_sixteen_graphs_replay(self):
        d=fixture()
        for vals in itertools.product(*DOMAINS.values()):
            g=dict(zip(DOMAINS,vals));m=DomainModel(g,d,21);optimize(m,2,seed=21);m.mix=1.;a=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'m.pkl';m.save(p);np.testing.assert_array_equal(a,DomainModel.load(p).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
    def test_domain_balance_and_explicit_size_outside_encoder(self):
        d=fixture();m=DomainModel(DEFAULT,d,21);self.assertEqual(m.tx.shape[1],31);np.testing.assert_array_equal(np.bincount(m.domain.numpy()),[12,12,12]);self.assertTrue(np.all(m.level.numpy()>0))
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])

if __name__=='__main__':unittest.main(verbosity=2)
