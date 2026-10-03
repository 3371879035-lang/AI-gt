"""Safety contracts for a shared-computer executor."""
from pathlib import Path
import hashlib,json,os,tempfile,unittest
from runner import alive,identity,validate_job,ROOT
class RunnerContracts(unittest.TestCase):
    def test_exact_identity(self):
        r=identity(os.getpid());self.assertTrue(alive(r))
        self.assertFalse(alive({**r,'create_time':r['create_time']-8}))
        self.assertFalse(alive({**r,'cmdline':r['cmdline']+['foreign']}))
    def test_foreign_job_rejected(self):
        with self.assertRaises(ValueError):validate_job(dict(root=r'D:\AI+钢铁'))
    def test_source_hash_prevents_dispatch(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'snapshots') as t:
            p=Path(t);source=p/'experiment_worker.py';source.write_text('print(1)',encoding='utf-8')
            job=dict(root=str(ROOT),source_directory=str(p),source_files={'experiment_worker.py':'wrong'})
            with self.assertRaises(ValueError):validate_job(job)
    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'snapshots') as t:
            job=dict(root=str(ROOT),source_directory=t,source_files={'../../worker_template.py':'not_used'})
            with self.assertRaises(ValueError):validate_job(job)
if __name__=='__main__':unittest.main()
