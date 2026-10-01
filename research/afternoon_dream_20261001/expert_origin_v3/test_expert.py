import tempfile,unittest
from pathlib import Path
import numpy as np
from expert_model import ExpertModel,DEFAULT,fit,optimize,critic

def fixture():
    r=np.random.default_rng(7);n=18;q=4;x=r.normal(size=(n,22));y=125+r.normal(size=n);p=y+r.normal(size=n)
    d={'fit_x':x,'fit_y':y,'fit_parent':p,'fit_parts':p[:,None]+r.normal(size=(n,8)),
       'fit_ids':np.arange(n).astype(str),'fit_sizes':np.full(n,12.),'query_x':r.normal(size=(q,22)),
       'query_y':125+r.normal(size=q),'query_parent':125+r.normal(size=q),'query_parts':125+r.normal(size=(q,8)),
       'query_ids':np.arange(100,100+q).astype(str)}
    for k in ('x','y','parent','parts','ids','sizes'):d['aug_'+k]=np.concatenate([d['fit_'+k]]*3)
    d['aug_sizes']=np.r_[np.full(n,12.),np.full(n,9.),np.full(n,14.)];d['control_prediction']=d['query_parent'].copy()
    return d

class ExpertChecks(unittest.TestCase):
    def test_mixture_is_actual_convex_expert_combination(self):
        d=fixture();m=ExpertModel(dict(DEFAULT,pc=False),d,61);m.mix=1.
        pred=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
        np.testing.assert_allclose(pred,d['query_parts'].mean(1),atol=1e-5,rtol=0)
        self.assertTrue((pred>=d['query_parts'].min(1)-1e-5).all());self.assertTrue((pred<=d['query_parts'].max(1)+1e-5).all())
    def test_all_origins_train_and_replay(self):
        for family in ('expert_gate','expert_attention'):
            for supervision in ('absolute','relative_rank'):
                d=fixture();g=dict(DEFAULT,family=family,supervision=supervision,head='bias_mixture')
                m,r=fit(g,d,62,2);m.mix=1.;p=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
                self.assertTrue(np.isfinite(p).all())
                with tempfile.TemporaryDirectory() as td:
                    path=Path(td)/'m.pkl';m.save(path)
                    np.testing.assert_array_equal(p,ExpertModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
    def test_query_answer_cannot_change_training(self):
        d=fixture();g=dict(DEFAULT,supervision='relative_rank');a=ExpertModel(g,d,63);optimize(a,2,seed=63);a.mix=1.
        d['query_y'][:]=1e9;b=ExpertModel(g,d,63);optimize(b,2,seed=63);b.mix=1.
        np.testing.assert_array_equal(a.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']),b.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
        self.assertFalse(hasattr(a,'query_y'))
    def test_self_query_rejected(self):
        d=fixture();m=ExpertModel(DEFAULT,d,64)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])
    def test_paired_training_row_identity_rejected(self):
        d=fixture();d['aug_ids'][18]='not_this_row'
        with self.assertRaises(ValueError):ExpertModel(DEFAULT,d,65)
    def test_undeclared_data_instruction_rejected(self):
        with self.assertRaises(ValueError):critic(dict(DEFAULT,official_score_reward=True))

if __name__=='__main__':unittest.main(verbosity=2)
