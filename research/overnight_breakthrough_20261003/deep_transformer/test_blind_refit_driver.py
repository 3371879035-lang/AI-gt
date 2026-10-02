"""Necessary dispatcher checks: partial/changed artifacts and duplicate driver."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import blind_refit_driver as d
class Tests(unittest.TestCase):
    def test_changed_artifact_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);job=dict(config={'a':1},target_steps=8,data_sha256='data',sources={'x':'h'})
            result=dict(config=job['config'],steps=8,completed_steps=8,data_sha256='data',sources=job['sources'],outer_query_labels_physically_absent=True,save_load_exact=True)
            for filename,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
                (p/filename).write_bytes(filename.encode());result[key]=d.sha(p/filename)
            d.write(p/'RESULT.json',result);d.validate_result(job,p/'RESULT.json')
            (p/'model.pkl').write_bytes(b'changed')
            with self.assertRaises(AssertionError):d.validate_result(job,p/'RESULT.json')
    def test_partial_artifact_cannot_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):d.validate_result({},Path(folder)/'RESULT.json')
    def test_duplicate_driver_does_not_overwrite_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);d.write(p/'DRIVER.json',d.identity(__import__('os').getpid()));before=d.sha(p/'DRIVER.json')
            with patch.object(d,'plan',return_value=({},Path('worker.py'),{})):
                with self.assertRaisesRegex(AssertionError,'already running'):d.run(p,1)
            self.assertEqual(before,d.sha(p/'DRIVER.json'))
if __name__=='__main__':unittest.main()
