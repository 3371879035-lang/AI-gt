"""Root numerical/semantic/isolation checks before any official FIT run."""
import importlib.util
import sys
import time
import unittest
from common import ROOT,write,sha
folder=ROOT/'posterior_trees_v20';sys.path.insert(0,str(folder))
spec=importlib.util.spec_from_file_location('test_posterior_source',folder/'test_model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
start=time.monotonic();suite=unittest.defaultTestLoader.loadTestsFromModule(m);r=unittest.TextTestRunner(verbosity=2).run(suite)
checks=dict(passed=r.wasSuccessful(),tests=r.testsRun,errors=len(r.errors),failures=len(r.failures),seconds=time.monotonic()-start,
    scope='tiny Bayesian sampler algebra/balance/semantic/isolation checks, not score evidence')
if not checks['passed']:raise SystemExit(1)
write(folder/'READY.json',dict(root_independent_checks=checks,sources={n:sha(folder/n) for n in ('model.py','test_model.py','METHOD.md')}))
print(checks)
