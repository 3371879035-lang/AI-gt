"""Check joint soft likelihood/routing/proposal/isolation before official FIT."""
import importlib.util
import sys
import time
import unittest
from common import ROOT, write, sha
folder = ROOT / 'soft_posterior_v21'
sys.path.insert(0, str(folder))
spec = importlib.util.spec_from_file_location('test_soft_source', folder / 'test_model.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
start = time.monotonic()
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(m))
checks = dict(passed=result.wasSuccessful(), tests=result.testsRun, errors=len(result.errors),
              failures=len(result.failures), seconds=time.monotonic()-start,
              scope='Tiny joint posterior, routing, MH and isolation; not score evidence')
if not checks['passed']: raise SystemExit(1)
write(folder / 'READY.json', dict(root_independent_checks=checks,
      sources={n: sha(folder / n) for n in ('model.py', 'posterior_model.py', 'test_model.py', 'METHOD.md')}))
print(checks)
