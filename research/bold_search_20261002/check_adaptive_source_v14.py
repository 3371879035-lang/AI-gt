import sys
import unittest
import time
from common import ROOT,write,sha

source=ROOT/'adaptive_geometry_v14'
sys.path.insert(0,str(source))
loader=unittest.TestLoader();suite=unittest.TestSuite()
for name in ('test_warm','test_model','test_adaptive'):
    suite.addTests(loader.loadTestsFromName(name))
start=time.monotonic();result=unittest.TextTestRunner(verbosity=1).run(suite)
gate=dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),
          failures=len(result.failures),seconds=time.monotonic()-start,
          scope='Primary adaptive equation, actual normalized radius, isolation and replay; not score evidence')
if not result.wasSuccessful():raise SystemExit(1)
write(source/'READY.json',dict(root_independent_checks=gate,
      sources={p.name:sha(p) for p in source.iterdir() if p.suffix in ('.py','.md')},
      primary_equations_read=True,eta_fixed=.01,rho_fixed=.05))
print(gate)
