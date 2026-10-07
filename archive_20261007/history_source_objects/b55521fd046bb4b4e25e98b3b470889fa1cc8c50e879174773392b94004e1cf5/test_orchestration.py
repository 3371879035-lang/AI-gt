import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from policy import Policy,decide,paired_noise,priority
from controller import noise_from_result,own_fold_learning_posterior,write,read


class Tests(unittest.TestCase):
    def curve(self,steps,scores):
        return [dict(step=s,selection=dict(score=y),training=dict(score=y+.3)) for s,y in zip(steps,scores)]
    def test_cold_grace_protects_weak_low_score(self):
        action=decide(Policy(),self.curve([0,320,1280],[80,83,84]),[320,1280,8192,32768],30,1e5,True)
        self.assertEqual(action['action'],'continue');self.assertEqual(action['target_steps'],8192)
    def test_no_four_post_grace_no_prune(self):
        action=decide(Policy(),self.curve([0,320,1280,8192],[96,95,94,93]),[320,1280,8192,16384,32768],30,1e5,True)
        self.assertEqual(action['action'],'continue')
    def test_actual_plateau_deepening_is_not_seed_sweep(self):
        action=decide(Policy(),self.curve([0,8192,10240,16384,20480],[96,95,95,95,95]),[320,8192,10240,16384,20480,32768],30,1e5,True,branch_available=True)
        self.assertEqual(action['action'],'deepen')
    def test_missing_checkpoint_blocks_no_prefix_restart(self):
        action=decide(Policy(),self.curve([0,320],[80,85]),[320,8192,32768],30,1e5,False)
        self.assertEqual(action['action'],'blocked')
    def test_deadline_stop_preserves_incumbent(self):
        action=decide(Policy(),self.curve([0,320],[80,85]),[320,8192,32768],30,1,True)
        self.assertEqual(action['action'],'stop');self.assertIn('wall_time',action['reason'])
    def test_noise_exact_identity_and_sign(self):
        a=np.ones((20,2));same=paired_noise(a,a);self.assertEqual(same['gain'],0);self.assertEqual(same['band'],0)
        better=paired_noise(a*.9,a);self.assertAlmostEqual(better['gain'],10)
        self.assertFalse(better['independent_run_noise_calibrated'])
    def test_worker_actual_loss_schema(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'loss.npz';np.savez(path,query_ids=np.arange(10),normalized_loss=np.ones((10,2)),parent_normalized_loss=np.ones((10,2))*1.1)
            noise=noise_from_result(dict(inner_loss_path=str(path)),Path(td));self.assertAlmostEqual(noise['gain'],10)
    def test_fold_learning_never_uses_other_fold(self):
        def row(fold,values):return dict(base_job=dict(fold=fold,config=dict(origin='direct')),component='x',curves=self.curve([320,1280],values))
        state=dict(jobs=dict(a=row('dev0',[90,91]),b=row('dev1',[0,100])))
        p=own_fold_learning_posterior(state,'dev0');self.assertEqual(len(p['observations']),1)
        self.assertEqual(p['observations'][0]['gain'],1)
    def test_atomic_unicode_paths(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'中文.json';write(path,dict(ok=True));self.assertTrue(read(path)['ok'])


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    root=Path(__file__).resolve().parent
    write(root/'TESTS.json',dict(passed=result.wasSuccessful(),tests_run=result.testsRun,
        actual_worker_resume_validated=False,scope='controller scientific actions, fold-only learning and matched noise schema; worker has own actual resume gate'))
    raise SystemExit(not result.wasSuccessful())
