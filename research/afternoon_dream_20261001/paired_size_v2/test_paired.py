import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from paired_model import PairedModel,DEFAULT,fit,critic
from adapter import fit as old_fit

def fixture():
    r=np.random.default_rng(5);n=24;q=6;x=r.normal(size=(n,22));y=125+r.normal(size=n);p=y+r.normal(size=n)
    d={'fit_x':x,'fit_y':y,'fit_parent':p,'fit_parts':p[:,None]+r.normal(size=(n,8)),
       'fit_ids':np.arange(n).astype(str),'fit_sizes':np.full(n,16.),'episode_count':np.array(0),
       'query_x':r.normal(size=(q,22)),'query_y':125+r.normal(size=q),'query_parent':125+r.normal(size=q),
       'query_parts':125+r.normal(size=(q,8)),'query_ids':np.arange(100,100+q).astype(str)}
    for k in ('x','y','parent','parts','ids','sizes'):d['aug_'+k]=np.concatenate([d['fit_'+k]]*3)
    d['aug_sizes']=np.r_[np.full(n,16.),np.full(n,12.),np.full(n,19.)]
    return d

class Checks(unittest.TestCase):
    def test_exact_same_independent_control(self):
        d=fixture();old,r1=old_fit({'family':'product','input':'expert_contrast','head':'residual','pc':True,'curriculum':'multi_fit'},d,51,50)
        new,r2=fit(DEFAULT,d,51,50)
        np.testing.assert_array_equal(old.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']),new.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
        self.assertEqual(r1['selected_steps'],r2['selected_steps']);self.assertEqual(r1['mix'],r2['mix'])
    def test_finite_size_head_coordinate(self):
        d=fixture();m=PairedModel(dict(DEFAULT,head='finite_size',pc=False),d,52)
        with torch.no_grad():m.net.head.bias[:]=torch.tensor([2.,3.])
        full=m.correction(d['query_x'],d['query_parent'],d['query_parts'])/m.error_scale
        half=m.correction(d['query_x'],d['query_parent'],d['query_parts'],sizes=12.)/m.error_scale
        np.testing.assert_allclose(full,2.,rtol=0,atol=1e-5);np.testing.assert_allclose(half,5.,rtol=0,atol=1e-5)
    def test_paired_row_identity_rejected(self):
        d=fixture();d['aug_ids'][24]='wrong'
        with self.assertRaises(ValueError):PairedModel(DEFAULT,d,53)
    def test_paired_target_alignment_rejected(self):
        d=fixture();d['aug_y'][24]+=1
        with self.assertRaises(ValueError):PairedModel(DEFAULT,d,54)
    def test_new_mechanisms_finite_and_save_load(self):
        for supervision in ('paired_mean','paired_consistency','paired_robust'):
            d=fixture();g=dict(DEFAULT,input='teacher_level',family='attention',head='finite_size',supervision=supervision)
            m,r=fit(g,d,55,2);m.mix=1
            p=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);self.assertTrue(np.isfinite(p).all())
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'m.pkl';m.save(path);q=PairedModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
            np.testing.assert_array_equal(p,q)
    def test_query_answer_does_not_enter_inference(self):
        d=fixture();m=PairedModel(dict(DEFAULT,head='finite_size',supervision='paired_consistency'),d,56);m.mix=1
        p=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);d['query_y'][:]=1e9
        np.testing.assert_array_equal(p,m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
    def test_self_query_rejected(self):
        d=fixture();m=PairedModel(DEFAULT,d,57)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])
    def test_unknown_source_instruction_rejected(self):
        with self.assertRaises(ValueError):critic(dict(DEFAULT,official_label_lookup=True))
if __name__=='__main__':unittest.main(verbosity=2)
