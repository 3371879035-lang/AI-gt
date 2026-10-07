import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from verification_worker import FIELDS,load_blind,frozen_refit
from sensitivity_context_model import DEFAULT
from test_sensitivity import fixture

class BlindChecks(unittest.TestCase):
    def test_blind_loader_rejects_query_targets(self):
        d=fixture();d={k:d[k] for k in FIELDS};d['query_y']=np.ones(len(d['query_ids']))
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'d.npz';np.savez(p,**d)
            with self.assertRaises(ValueError):load_blind(p)
    def test_frozen_refit_has_no_selection_target(self):
        d={k:v for k,v in fixture().items() if k in FIELDS};m,a=frozen_refit(DEFAULT,d,22,2,1.)
        self.assertNotIn('query_y',d);d['query_x'][:]+=2;n,b=frozen_refit(DEFAULT,d,22,2,1.)
        for k,v in m.net.state_dict().items():torch.testing.assert_close(v,n.net.state_dict()[k],rtol=0,atol=0)
        self.assertTrue(np.isfinite(a).all())
    def test_pickle_exact_refit_prediction(self):
        d={k:v for k,v in fixture().items() if k in FIELDS};m,a=frozen_refit(DEFAULT,d,22,2,1.)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'m.pkl';m.save(p);b=m.load(p).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'],d['query_sensitivity']);np.testing.assert_array_equal(a,b)

if __name__=='__main__':unittest.main(verbosity=2)
