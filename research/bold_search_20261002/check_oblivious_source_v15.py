"""Independent engineering checks; no official-data score authorization."""
import importlib
import sys
import time
import unittest
from common import ROOT, write, sha

source = ROOT / 'oblivious_tables_v15'
sys.path.insert(0, str(source))
start = time.monotonic()
suite = unittest.defaultTestLoader.loadTestsFromName('test_model')
result = unittest.TextTestRunner(verbosity=1).run(suite)
record = dict(passed=result.wasSuccessful(), tests=result.testsRun,
              errors=len(result.errors), failures=len(result.failures), seconds=time.monotonic()-start,
              scope='tiny routing equation, gradient and isolation engineering; not a score')
if not result.wasSuccessful():
    write(source/'FAILED_ENGINEERING.json', record)
    raise SystemExit(1)
write(source/'READY.json', dict(root_independent_checks=record,
      sources={name: sha(source/name) for name in ('model.py', 'test_model.py', 'METHOD.md')}))
print(record)
