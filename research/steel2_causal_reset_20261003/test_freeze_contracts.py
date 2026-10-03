"""Frozen seed and explicit per-model resource profile survive job construction."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import freeze as freezer
from runner import ROOT,sha
class FreezeContracts(unittest.TestCase):
    def test_seed_and_memory_profile_survive_frozen_job(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'snapshots') as folder:
            root=Path(folder)
            for sub in ('reviews','snapshots','proposals','jobs','data/parents_w07/dev0'):
                (root/sub).mkdir(parents=True)
            source=root/'model.py';source.write_text('VALUE=1\n','utf-8')
            (root/'experiment_worker_v2.py').write_text('VALUE=2\n','utf-8')
            for sub in ('data/dataset.npz','data/protocol.json','data/parents_w07/dev0/predictions.npz'):
                (root/sub).write_bytes(b'only-a-hash-fixture')
            (root/'data/parents_w07/dev0/metadata.json').write_text(json.dumps({'parent_recipe_hash':'fixture'}),'utf-8')
            gate={'status':'ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED','source_files':{'model.py':sha(source)},'causal_change':'new fixture'}
            (root/'reviews/gate.json').write_text(json.dumps(gate),'utf-8')
            c={'experiment_id':'CONTROL','module':'model.py','config':{},'exact_control':'CONTROL','memory_estimate_gib':.6}
            with patch('freeze.ROOT',root):
                result=freezer.freeze([c],{'model.py':source},'fixture','gate.json',folds=('dev0',),seed=2026100301)
            job=json.loads((root/'jobs/CONTROL_dev0.json').read_text('utf-8'))
            proposal=json.loads(Path(job['proposal_path']).read_text('utf-8'))
            self.assertEqual(job['seed'],2026100301)
            self.assertEqual(proposal['job_seed'],job['seed'])
            self.assertEqual(job['memory_estimate_gib'],.6)
            self.assertEqual(result['jobs'],['CONTROL_dev0'])
    def test_malformed_seeds_rejected_before_any_writes(self):
        for value in (True,-1,2**32,1.5,'17'):
            with self.assertRaisesRegex(ValueError,'integer seed'):
                freezer.freeze([],{},'unused','unused',seed=value)
if __name__=='__main__':unittest.main()
