"""Targeted root utility checks; old immutable snapshots are not changed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch,Mock
import common

class Checks(unittest.TestCase):
    def test_transient_replace_retry_preserves_payload(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'LIVE.json';real=common.os.replace;calls=[]
            def intermittent(src,dst):
                calls.append((src,dst))
                if len(calls)<3:raise PermissionError('Transient status reader')
                return real(src,dst)
            with patch('common.os.replace',intermittent),patch('common.time.sleep') as sleep:
                common.write(p,dict(stage='验证',value=7))
                self.assertEqual(sleep.call_count,2)
            self.assertEqual(json.loads(p.read_text(encoding='utf8')),dict(stage='验证',value=7))
            self.assertEqual(len(calls),3)
    def test_persistent_replace_failure_remains_visible(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'LIVE.json'
            with patch('common.os.replace',side_effect=PermissionError('Persistent')),patch('common.time.sleep') as sleep:
                with self.assertRaises(PermissionError):common.write(p,dict(value=3))
                self.assertEqual(sleep.call_count,4)
            self.assertTrue(p.with_suffix('.json.partial').exists());self.assertFalse(p.exists())
    def test_reused_pid_never_reads_other_command(self):
        process=Mock();process.create_time.return_value=19.
        with patch('psutil.Process',return_value=process):
            self.assertFalse(common.alive(dict(pid=100,created=18.,exe='own',cmdline=['own'])))
        process.exe.assert_not_called();process.cmdline.assert_not_called()
    def test_known_identity_reads_only_own_process(self):
        process=Mock();process.create_time.return_value=18.;process.exe.return_value='own';process.cmdline.return_value=['own']
        with patch('psutil.Process',return_value=process):
            self.assertTrue(common.alive(dict(pid=100,created=18.,exe='own',cmdline=['own'])))
if __name__=='__main__':unittest.main()
