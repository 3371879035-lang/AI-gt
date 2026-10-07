"""Root score/Fisher/optimization and isolation engineering gates."""
import sys
import time
import unittest
from common import ROOT,write,sha
source=ROOT/'natural_distribution_v17';sys.path.insert(0,str(source));start=time.monotonic()
result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromName('test_model'))
record=dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures),
    seconds=time.monotonic()-start,scope='Score/Fisher/natural field/backtracking and FIT/query isolation, not score evidence')
if not record['passed']:write(source/'FAILED_ENGINEERING.json',record);raise SystemExit(1)
write(source/'READY.json',dict(root_independent_checks=record,sources={n:sha(source/n) for n in ('model.py','test_model.py','METHOD.md')}))
print(record)
