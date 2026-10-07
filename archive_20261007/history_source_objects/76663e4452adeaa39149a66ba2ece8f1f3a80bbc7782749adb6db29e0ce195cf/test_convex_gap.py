"""Engineering tests for diagnostic semantics, no training candidate claims."""
import hashlib,json,unittest
from pathlib import Path
import numpy as np
import torch
from diagnose_convex_gap import Features,solve,HERE
torch.set_num_threads(1)
NAMES=['f'+str(i) for i in range(21)]+['spout_no']

class Contracts(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(3).normal(size=(64,22));self.x[:,-1]=np.arange(64)%2
    def test_actual_torch32_RBF_channels(self):
        f=Features(self.x,NAMES);a=f.transform(self.x,True)
        z=((self.x[:,:21]-f.center[:21])/f.scale[:21]).clip(-8,8).astype('float32')
        expected=torch.exp(-((torch.from_numpy(z)[:,:,None]-torch.linspace(-3,3,9)[None,None,:])/.75).square()).numpy().reshape(64,-1)
        self.assertTrue(np.array_equal(a[:,22:211],expected))
    def test_query_does_not_change_fit_statistics(self):
        f=Features(self.x,NAMES);before=[v.copy() for v in (f.center,f.scale,f.levels)]
        q=np.full((6,22),1e10);q[:,-1]=97.;out=f.transform(q,True)
        self.assertEqual(out.shape,(6,213));self.assertTrue(np.isfinite(out).all())
        self.assertTrue(all(np.array_equal(a,b) for a,b in zip(before,(f.center,f.scale,f.levels))))
        self.assertTrue((out[:,-2:]==0).all())
    def test_physical_LAD_constant_is_median_not_mean(self):
        y=np.array([1.,2.,2.,2.,50.]);b,c,s,diag=solve(np.ones((5,1)),y)
        self.assertLess(abs(c+s*b[0]-2.),1e-7)
        self.assertLess(diag['max_constraint_violation'],1e-6)
    def test_redundant_columns_preserve_original_predictions(self):
        z=np.linspace(-1,1,40);a=np.c_[np.ones(40),z,z,2*z];y=120.+5*z
        b,c,s,diag=solve(a,y)
        self.assertLess(abs(c+s*(a@b)-y).max(),1e-6)
        self.assertEqual(diag['numerical_column_rank'],2)

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests=result.testsRun,source_files={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ('test_convex_gap.py','diagnose_convex_gap.py','audit_additive.py')},
      candidate_worker_API_tested=False,scope='Diagnostic basis/convergence/boundary engineering tests only; no proposed model source.')
    (HERE/'DIAGNOSTIC_TESTS.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
