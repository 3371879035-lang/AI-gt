import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import baseline_protocol
from capacity_matched_features import assemble_capacity_matched, calibrated_origin


class CapacityMatchedTests(unittest.TestCase):
    def fixture(self):
        p={'rows':24,'selection_fraction':.2,'selection_seed':4,'parent_oof_splits':3,'parent_oof_seed':7}
        arrays,trace=baseline_protocol.nested_bundle(np.arange(18),np.arange(18,24),p,
            lambda a,b:(np.tile([500.,120.],(len(b),1)),{}))
        original={k:np.full((len(arrays[idx]),20),j+1.) for j,(k,idx) in enumerate(
            [('selection_train_oof','selection_train_idx'),('selection_valid','selection_valid_idx'),
             ('outer_train_oof','train_idx'),('outer_valid','valid_idx')])}
        return arrays,original,trace

    def test_training_unchanged_query_averages_own_origin(self):
        arrays,original,trace=self.fixture();calls=[]
        def replay(record,query):
            self.assertFalse(np.intersect1d(record['fit_idx'],query).size)
            calls.append((record,query));origin=np.full(len(query),100.+len(record['fit_idx']))
            return np.tile((origin+query)[:,None],(1,20)),origin
        out=assemble_capacity_matched(arrays,original,trace,replay)
        self.assertEqual(len(calls),6)
        for k in ['selection_train_oof','outer_train_oof']:
            np.testing.assert_array_equal(out[k],original[k])
        for stage,key in [('selection_train_oof','selection_valid_idx'),('outer_train_oof','valid_idx')]:
            expected=np.mean([arrays[key]/(100.+len(v['fit_idx'])) for v in trace if v['stage'].startswith(stage+'/')],axis=0)
            target='selection_valid' if stage=='selection_train_oof' else 'outer_valid'
            np.testing.assert_allclose(out[target][:,0],expected)

    def test_overlap_or_missing_inner_teacher_fails_closed(self):
        arrays,original,trace=self.fixture();calls=[]
        def replay(v,q):calls.append(1);return np.ones((len(q),20)),np.ones(len(q))
        with self.assertRaises(ValueError):assemble_capacity_matched(arrays,original,trace[1:],replay)
        trace[0]['fit_idx'].append(int(arrays['selection_valid_idx'][0]))
        with self.assertRaises(ValueError):assemble_capacity_matched(arrays,original,trace,replay)
        self.assertEqual(calls,[])

    def test_actual_member_roles_and_calibration_formula(self):
        roles={'base6':list(range(7)), 'top16':list(range(3,19))}
        matrix=np.tile(np.arange(20)+100.,(4,1))
        expected=.5*(.7*matrix[:,-1]+.3*matrix[:,:7].mean(1))+.5*matrix[:,3:19].mean(1)-.03
        np.testing.assert_allclose(calibrated_origin(matrix,roles,.03),expected)
        with self.assertRaises(ValueError):calibrated_origin(matrix,{'base6':[0],'top16':list(range(16))},0)


if __name__=='__main__':unittest.main()
