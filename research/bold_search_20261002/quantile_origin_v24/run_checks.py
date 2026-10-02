"""Run necessary implementation checks before freezing actual experiments."""
import time
import unittest
from common import ROOT,write
start=time.monotonic()
suite=unittest.TestSuite()
loader=unittest.TestLoader()
for name in ('test_primitives','test_quantile','test_rank','test_field','test_soft','test_posterior'):
    suite.addTests(loader.loadTestsFromName(name))
result=unittest.TextTestRunner(verbosity=1).run(suite)
write(ROOT/'TESTS.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,
      errors=len(result.errors),failures=len(result.failures),seconds=time.monotonic()-start,
      scope='tiny engineering isolation/numerical/replay checks, not competition scores'))
if not result.wasSuccessful():
    raise SystemExit(1)
