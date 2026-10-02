"""Boundary and evidence checks, not another research fit or worker smoke."""
import copy, json, pathlib, unittest
import numpy as np
from sklearn.model_selection import KFold
import diagnose_conditional_signal as d

class DiagnosticBoundaries(unittest.TestCase):
    def test_nested_label_boundary_rejects_panel_label(self):
        m=d.read(d.ROOT/'data/parents_w07/dev0/metadata.json')
        t=next(z for z in m['fit_trace'] if z['stage']=='selection_train_oof/inner0')
        self.assertGreater(len(d.index_checks(t['detail'],set(t['fit_idx']))),0)
        bad=copy.deepcopy(t['detail']);bad['injected_fit_idx']=[t['eval_idx'][0]]
        with self.assertRaises(AssertionError):d.index_checks(bad,set(t['fit_idx']))

    def test_cv_trace_hashes_reconstruct_and_exclude_whole_panel(self):
        report=d.read(d.OUT/'FIT_CONTAINED_SIGNAL_DIAGNOSTIC.json')
        for f in report['folds']:
            with np.load(f['array_path']) as z:A=z['fit_idx'];pid=z['panel']
            meta=d.read(d.ROOT/f"data/parents_w07/{f['fold']}/metadata.json")
            seen=np.zeros(len(A),int);lookup={int(v):i for i,v in enumerate(A)}
            panels=[t for t in meta['fit_trace'] if t['stage'].startswith('selection_train_oof/')]
            for pi,t in enumerate(panels):
                loc=np.array([lookup[h] for h in t['eval_idx']])
                self.assertTrue(np.all(pid[loc]==pi));self.assertFalse(set(t['fit_idx'])&set(t['eval_idx']))
                for ci,(tr,va) in enumerate(KFold(3,shuffle=True,random_state=d.PROTOCOL['split_seed']).split(loc)):
                    trace=next(q for q in f['cv_traces'] if q['panel']==pi and q['cv_fold']==ci)
                    self.assertEqual(trace['probe_train_hash'],d.ih(A[loc[tr]]))
                    self.assertEqual(trace['probe_eval_hash'],d.ih(A[loc[va]]))
                    self.assertEqual(trace['scaler_fit_rows_hash'],trace['probe_train_hash'])
                    self.assertFalse(set(A[loc[va]])&set(t['fit_idx']));seen[loc[va]]+=1
            self.assertTrue(np.all(seen==1))

    def test_report_bound_to_source_arrays_and_metrics(self):
        r=d.read(d.OUT/'FIT_CONTAINED_SIGNAL_DIAGNOSTIC.json')
        self.assertEqual(r['source_sha256'],d.sha(d.__file__))
        for f in r['folds']:
            self.assertEqual(f['array_sha256'],d.sha(f['array_path']))
            with np.load(f['array_path']) as z:
                residual=z['truth']-z['baseline'];self.assertTrue(np.array_equal(residual,z['residual']))
                for arm,s in f['evaluation'].items():
                    self.assertAlmostEqual(s['MAE'],float(abs(residual-z[arm]).mean()),places=12)
                self.assertGreater(np.std(z['nonlinear_median']),.1)

    def test_fit_only_preprocessing_nominal_unknown_and_frozen(self):
        with np.load(d.ROOT/'data/dataset.npz') as z:
            x=z['X'][:40].copy();names=z['names'].tolist()
        tf,meta=d.preprocess_fit(x,names);before=tf(x);query=x[:1].copy()
        query[0,names.index('spout_no')]=max(meta['nominal_levels'])+1000
        query[0,names.index('air_volume')]=1e12
        self.assertEqual(tf(query)[0,-1],1)
        self.assertTrue(np.array_equal(tf(x),before))

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(DiagnosticBoundaries)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',run=result.testsRun,
      failures=len(result.failures),errors=len(result.errors),source_files={
        pathlib.Path(d.__file__).name:d.sha(d.__file__),pathlib.Path(__file__).name:d.sha(__file__)},
      diagnostic_result_sha256=d.sha(d.OUT/'FIT_CONTAINED_SIGNAL_DIAGNOSTIC.json'),
      worker_model_created=False,formal_training_started=False)
    (d.OUT/'BOUNDARY_TEST_REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
