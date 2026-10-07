"""Necessary export/metric-gate protocol checks without any real refit."""
import json,tempfile,unittest
from pathlib import Path
from unittest import mock
import numpy as np
import full_export as export
import verification as verify

class Checks(unittest.TestCase):
    def test_stable_csv_zip_322_and_id_order(self):
        ids=np.array(['engineering_'+str(i) for i in range(322)])
        p=np.column_stack([np.linspace(100,200,322),np.linspace(90,130,322)])
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b'
            export.write_submission(a,ids,p);export.write_submission(b,ids,p)
            export.validate_submission(a,ids)
            self.assertEqual(export.sha(a/'result.csv'),export.sha(b/'result.csv'))
            self.assertEqual(export.sha(a/'求放过_bf_tap_predict_round2.zip'),export.sha(b/'求放过_bf_tap_predict_round2.zip'))
            with self.assertRaises(ValueError):export.validate_submission(a,ids[::-1])
    def test_direct_raw22_nan_reserved_no_teacher(self):
        x=np.arange(66,dtype=float).reshape(3,22);p=export.head_x(x,'direct')
        np.testing.assert_array_equal(p[:,:22],x);self.assertTrue(np.isnan(p[:,22:]).all())
        with self.assertRaises(ValueError):export.head_x(np.full((3,22),np.nan),'direct')
    def test_time_requires_actual_positive_parent(self):
        x=np.ones((3,22));parent=np.full((3,2),100.)
        np.testing.assert_array_equal(export.head_x(x,'time',parent)[:,22:],parent)
        with self.assertRaises(ValueError):export.head_x(x,'time')
        with self.assertRaises(ValueError):export.head_x(x,'time',-parent)
    def test_build_path_cannot_escape(self):
        with self.assertRaises(ValueError):export.safe_build('D:/AI+钢铁/not_a_full_build')
        with self.assertRaises(ValueError):export.safe_build(export.BUILD_ROOT)
    def test_metric_truth_never_opened_without_passed_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);verify.write(p/'PRE_METRIC_GATE.json',dict(passed=False,query_truth_not_opened=True))
            with mock.patch.object(verify,'npz',side_effect=AssertionError('No NPZ may open')) as opened:
                with self.assertRaises(ValueError):verify.metrics(p)
                opened.assert_not_called()
    def test_freeze_refuses_unfinished_or_unobserved_branches(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run';run.mkdir();verify.write(run/'STATE.json',dict(jobs={'not_complete':dict(completed_steps=0)}))
            with self.assertRaises(ValueError):verify.freeze(run,Path(d)/'verification')
            self.assertFalse((Path(d)/'verification/OUTER_FREEZE.json').exists())
    def test_zero_parent_is_not_new_full_candidate(self):
        fake=type('Verifier',(),{'source_gate':staticmethod(lambda x:None),'chosen_result':staticmethod(lambda p,s:dict(steps=0))})
        with mock.patch.object(export,'module',return_value=fake):
            with self.assertRaises(ValueError):export.recipe_from_actual('unused-result.json')
    def test_selected_point_requires_actual_artifact_hashes(self):
        s=verify.read(verify.ROOT/'SESSION.json');fold='dev0'
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);r=dict(stage='inner',sources=s['sources'],fold=fold,data_sha256=s['plans'][fold]['inner_sha256'],
                steps=320,completed_steps=320,config=dict(max_steps=32768),model_sha256='wrong')
            (out/'model.pkl').write_bytes(b'not a valid trained model');verify.write(out/'RESULT.json',r)
            with self.assertRaises(ValueError):verify.chosen_result(out/'RESULT.json',s)
    def test_locked_full_build_mutation_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'required').write_bytes(b'expected')
            export.write(out/'LOCKS.json',{'required':export.sha(out/'required')});export.write(out/'BUILD_STATUS.json',dict(locks_sha256=export.sha(out/'LOCKS.json')))
            (out/'required').write_bytes(b'changed')
            with mock.patch.object(export,'safe_build',return_value=out):
                with self.assertRaises(ValueError):export.check(out)

if __name__=='__main__':unittest.main(verbosity=2)
