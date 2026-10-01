import itertools,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from pair_model import DEFAULT,DOMAINS,PairModel,optimize,aggregate,neighbors

def fixture():
    r=np.random.default_rng(12);n=18;q=4;x=r.normal(size=(n,22));y=125+r.normal(size=n);p=y+r.normal(size=n)
    d={'fit_x':x,'fit_y':y,'fit_parent':p,'fit_parts':p[:,None]+r.normal(size=(n,8)),
       'fit_ids':np.arange(n).astype(str),'fit_sizes':np.full(n,12.),'query_x':r.normal(size=(q,22)),
       'query_y':125+r.normal(size=q),'query_parent':125+r.normal(size=q),'query_parts':125+r.normal(size=(q,8)),
       'query_ids':np.arange(100,100+q).astype(str),'episode_count':np.array(3)}
    for k in ('x','y','parent','parts','ids','sizes'):d['aug_'+k]=np.tile(d['fit_'+k],(3,1)) if d['fit_'+k].ndim==2 else np.tile(d['fit_'+k],3)
    d['aug_sizes']=np.r_[np.full(n,12.),np.full(n,9.),np.full(n,14.)]
    for e in range(3):
        qi=np.arange(6*e,6*(e+1));mi=np.setdiff1d(np.arange(n),qi)
        for prefix,ix in [('query',qi),('memory',mi)]:
            for k in ('x','y','parent','parts','ids','sizes'):d[f'e{e}_{prefix}_{k}']=d['fit_'+k][ix].copy()
            d[f'e{e}_{prefix}_sizes']=np.full(len(ix),12 if prefix=='query' else 8.)
    return d

class PairChecks(unittest.TestCase):
    def test_antisymmetry_and_potential_cycle(self):
        for mode in DOMAINS['comparison']:
            m=PairModel(dict(DEFAULT,comparison=mode),fixture(),72);optimize(m,2,seed=72)
            a,b=m.episode_tensors[0][:2];a=a[:4];b=b[:4];m.net.eval()
            with torch.enable_grad():
                ab=m.compare(a,b)[0];ba=m.compare(b,a)[0]
                torch.testing.assert_close(ab,-ba,atol=1e-7,rtol=0)
                if mode=='potential':
                    c=b.roll(1,0);cycle=ab+m.compare(b,c)[0]+m.compare(c,a)[0]
                    torch.testing.assert_close(cycle,torch.zeros_like(cycle),atol=1e-7,rtol=0)

    def test_query_perturbations_do_not_change_training_or_retrieval(self):
        d=fixture();a=PairModel(DEFAULT,d,72);optimize(a,2,seed=72)
        d['query_y'][:]=1e9;d['query_x'][:]=-1e9;b=PairModel(DEFAULT,d,72);optimize(b,2,seed=72)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
        np.testing.assert_array_equal(a.center,b.center)

    def test_reference_label_shift_equivariance(self):
        m=PairModel(DEFAULT,fixture(),72);optimize(m,2,seed=72)
        d=fixture();before=m.correction(d['query_x'],d['query_parent'],d['query_parts'])
        mem=list(m.full_memory);mem[1]=mem[1]+2.;m.full_memory=tuple(mem)
        after=m.correction(d['query_x'],d['query_parent'],d['query_parts'])
        np.testing.assert_allclose(after,before+2.,rtol=0,atol=1e-10)

    def test_all_sixteen_graphs_train_and_replay(self):
        for values in itertools.product(*DOMAINS.values()):
            g=dict(zip(DOMAINS,values));d=fixture();m=PairModel(g,d,73);optimize(m,2,seed=73);m.mix=1.
            a=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'m.pkl';m.save(path)
                np.testing.assert_array_equal(a,PairModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))

    def test_episode_query_memory_overlap_rejected(self):
        d=fixture();d['e0_memory_ids'][0]=d['e0_query_ids'][0]
        with self.assertRaises(ValueError):PairModel(DEFAULT,d,72)

    def test_foreign_episode_target_and_identity_rejected(self):
        d=fixture();d['e0_query_y'][0]+=1
        with self.assertRaises(ValueError):PairModel(DEFAULT,d,72)
        d=fixture();m=PairModel(DEFAULT,d,72)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])

    def test_median_mean_and_feature_retrieval(self):
        v=np.array([[1.,4.,10.]]);w=np.array([[1.,3.,1.]])
        np.testing.assert_array_equal(aggregate(v,w,'weighted_median'),[4.])
        np.testing.assert_allclose(aggregate(v,w,'weighted_mean'),[4.6])
        q=np.zeros((1,32));mem=np.zeros((3,32));mem[:,0]=[1,3,2];ix,_=neighbors(q,mem,2)
        np.testing.assert_array_equal(ix,[[0,2]])

if __name__=='__main__':unittest.main(verbosity=2)
