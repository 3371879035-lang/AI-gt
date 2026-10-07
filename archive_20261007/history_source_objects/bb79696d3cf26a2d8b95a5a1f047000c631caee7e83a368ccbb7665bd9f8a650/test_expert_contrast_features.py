import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import baseline_protocol
from expert_contrast_features import assemble


class ContrastBoundaryTests(unittest.TestCase):
    def fixture(self):
        p={'rows':24,'selection_fraction':.2,'selection_seed':4,'parent_oof_splits':3,'parent_oof_seed':7}
        return baseline_protocol.nested_bundle(np.arange(18),np.arange(18,24),p,
            lambda a,b:(np.tile([500.,120.],(len(b),1)),{}))

    def test_actual_nested_coverage_and_order(self):
        arrays,trace=self.fixture();calls=[]
        def fake(fit,query):
            self.assertFalse(np.intersect1d(fit,query).size);calls.append((fit,query))
            return np.tile(query[:,None]+120.,(1,20))
        out=assemble(arrays,trace,fake);self.assertEqual(len(calls),8)
        for stage,key in [('selection_train_oof','selection_train_idx'),('selection_valid','selection_valid_idx'),('outer_train_oof','train_idx'),('outer_valid','valid_idx')]:
            np.testing.assert_allclose(out[stage][:,0],arrays[key]/120.)

    def test_bad_teacher_and_missing_coverage_rejected(self):
        arrays,trace=self.fixture();fake=lambda a,b:np.tile([120.]*20,(len(b),1))
        with self.assertRaises(ValueError):assemble(arrays,trace[:-1],fake)
        trace[0]['fit_idx'].append(trace[0]['eval_idx'][0])
        with self.assertRaises(ValueError):assemble(arrays,trace,fake)


if __name__=='__main__':unittest.main()
