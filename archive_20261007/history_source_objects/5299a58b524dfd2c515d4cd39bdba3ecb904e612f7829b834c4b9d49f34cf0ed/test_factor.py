import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from factor_model import DEFAULT,DOMAINS,FactorModel,FactorNet,helmert_basis,split_experts,optimize


def fixture():
    r=np.random.default_rng(12);n=18;q=4;x=r.normal(size=(n,22));y=125+r.normal(size=n);p=y+r.normal(size=n)
    d={'fit_x':x,'fit_y':y,'fit_parent':p,'fit_parts':p[:,None]+r.normal(size=(n,8)),
       'fit_ids':np.arange(n).astype(str),'fit_sizes':np.full(n,12.),'query_x':r.normal(size=(q,22)),
       'query_y':125+r.normal(size=q),'query_parent':125+r.normal(size=q),'query_parts':125+r.normal(size=(q,8)),
       'query_ids':np.arange(100,100+q).astype(str)}
    for k in ('x','y','parent','parts','ids','sizes'):d['aug_'+k]=np.concatenate([d['fit_'+k]]*3)
    d['aug_sizes']=np.r_[np.full(n,12.),np.full(n,9.),np.full(n,14.)]
    return d


class FactorChecks(unittest.TestCase):
    def test_helmert_preserves_bank_and_removes_common_shift(self):
        h=helmert_basis();np.testing.assert_allclose(h.T@h,np.eye(8),atol=1e-14)
        p=np.array([120.,130.]);parts=np.arange(16).reshape(2,8)+120
        common,relative=split_experts(p,parts)
        np.testing.assert_allclose(common[:,None]+relative@h.T,np.c_[p,parts],atol=1e-12)
        shifted,new=split_experts(p+7,parts+7)
        np.testing.assert_allclose(new,relative,atol=1e-12);np.testing.assert_allclose(shifted,common+7)

    def test_whitening_and_training_exclude_query_features_targets(self):
        d=fixture();g=dict(DEFAULT,input='whitened',pc=True);a=FactorModel(g,d,72);optimize(a,2,seed=72)
        d['query_y'][:]=1e9;d['query_x'][:]=-1e9;d['query_parent'][:]=1e9;d['query_parts'][:]=1e9
        b=FactorModel(g,d,72);optimize(b,2,seed=72)
        np.testing.assert_array_equal(a.whitener,b.whitener);np.testing.assert_array_equal(a.factor_center,b.factor_center)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)

    def test_latent_PC_actually_changes_state_and_lowers_energy(self):
        torch.manual_seed(81);net=FactorNet(dict(DEFAULT,pc=True));x=torch.randn(5,32)
        with torch.enable_grad():out,h,direct,z=net.infer(x,False)
        self.assertGreater(float((z-h).square().mean().detach()),0.)
        self.assertLess(float(net.energy(z,h,x).sum().detach()),float(net.energy(h,h,x).sum().detach()))
        self.assertEqual(net.decoder[0].in_features,16)

    def test_all_structures_fit_and_exact_replay(self):
        import itertools
        for family,inp,pc in itertools.product(*DOMAINS.values()):
            d=fixture();g={'family':family,'input':inp,'pc':pc};m=FactorModel(g,d,71);optimize(m,2,seed=71);m.mix=1.
            a=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'m.pkl';m.save(path)
                np.testing.assert_array_equal(a,FactorModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))

    def test_bad_pairing_and_self_query_rejected(self):
        d=fixture();m=FactorModel(DEFAULT,d,73)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])
        d['aug_ids'][18]='unaligned'
        with self.assertRaises(ValueError):FactorModel(DEFAULT,d,73)


if __name__=='__main__':unittest.main(verbosity=2)
