import tempfile,unittest
from pathlib import Path
import numpy as np
from test_pair import fixture
from verification_worker import FIELDS,load_blind,frozen_refit
from pair_model import PairModel,DEFAULT
from posterior_model import DEFAULT as POSTERIOR_DEFAULT
from hierarchical_model import DEFAULT as HIERARCHICAL_DEFAULT

def blind():
    d=fixture();d.pop('query_y');return d

class BlindChecks(unittest.TestCase):
    def test_exact_fields_load(self):
        d=blind();self.assertEqual(set(d),FIELDS)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'d.npz';np.savez_compressed(p,**d);self.assertEqual(set(load_blind(p)),FIELDS)
    def test_reject_external_labels(self):
        for field in ('query_y','query_iron','outer_y','outer_iron','answer'):
            d=blind();d[field]=np.ones(4)
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'d.npz';np.savez_compressed(p,**d)
                with self.assertRaises(ValueError):load_blind(p)
    def test_episode_targets_must_be_fit_targets(self):
        d=blind();d['e0_query_y'][0]+=1
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'d.npz';np.savez_compressed(p,**d)
            with self.assertRaises(ValueError):load_blind(p)
    def test_external_query_overlap(self):
        d=blind();d['query_ids'][0]=d['fit_ids'][0]
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'d.npz';np.savez_compressed(p,**d)
            with self.assertRaises(ValueError):load_blind(p)
    def test_frozen_pair_and_context_replay(self):
        graphs=[HIERARCHICAL_DEFAULT,dict(HIERARCHICAL_DEFAULT,family="hierarchical_attention"),dict(HIERARCHICAL_DEFAULT,prior="zero"),POSTERIOR_DEFAULT,dict(POSTERIOR_DEFAULT,family='posterior_attention'),DEFAULT,dict(DEFAULT,family='pair_attention',comparison='odd_conditioned'),dict(family='context_attention',input='expert_contrast',head='residual',pc=True,curriculum='original'),dict(family='context_kernel',input='expert_contrast',head='residual',pc=False,curriculum='original')]
        d=blind()
        for g in graphs:
            m,a=frozen_refit(g,d,21,2,1.);_,b=frozen_refit(g,d,21,2,1.);np.testing.assert_array_equal(a,b)
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'m.pkl';m.save(p);np.testing.assert_array_equal(a,PairModel.load(p).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))

if __name__=='__main__':unittest.main(verbosity=2)
