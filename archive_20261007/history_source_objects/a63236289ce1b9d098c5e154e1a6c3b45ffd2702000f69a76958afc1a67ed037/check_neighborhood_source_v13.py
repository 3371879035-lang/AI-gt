"""Root-run necessary engineering gates for a new, finite training mechanism."""
import sys
import unittest
import time
from common import ROOT, write, sha

source=ROOT/'neighborhood_risk_v13'
sys.path.insert(0,str(source))
suite=unittest.TestSuite()
loader=unittest.TestLoader()
for name in ('test_warm','test_model'):
    suite.addTests(loader.loadTestsFromName(name))
start=time.monotonic()
result=unittest.TextTestRunner(verbosity=1).run(suite)
gate=dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),
          failures=len(result.failures),seconds=time.monotonic()-start,
          scope='Analytic mechanism, exact restoration, isolation and serialization; no score claim')
if not result.wasSuccessful():raise SystemExit(1)
write(source/'READY.json',dict(root_independent_checks=gate,
      sources={p.name:sha(p) for p in source.iterdir() if p.suffix in ('.py','.md')},
      primary_equations_read=True,ASAM_included=False))
print(gate)
