"""Independent tiny numerical/semantic checks before any official-data fit."""
import importlib.util
import sys
import time
import unittest
from common import ROOT,write,sha
folder=ROOT/'rule_ensemble_v18';sys.path.insert(0,str(folder))
spec=importlib.util.spec_from_file_location('test_rule_source',folder/'test_model.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
start=time.monotonic();suite=unittest.defaultTestLoader.loadTestsFromModule(module)
result=unittest.TextTestRunner(verbosity=2).run(suite)
checks=dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures),
            seconds=time.monotonic()-start,scope='tiny engineering semantic/numerical/isolation checks, not competition performance')
if not checks['passed']:raise SystemExit(1)
write(folder/'READY.json',dict(root_independent_checks=checks,
      sources={name:sha(folder/name) for name in ('model.py','test_model.py','METHOD.md')}))
print(checks)
