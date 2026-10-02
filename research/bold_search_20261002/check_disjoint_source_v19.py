"""Root checks new label-role protocol before any official-data fit."""
import importlib.util
import sys
import time
import unittest
from common import ROOT,read,write,sha
folder=ROOT/'disjoint_rules_v19';sys.path.insert(0,str(folder))
u=read(folder/'UTILITY_PROVENANCE.json')
if sha(folder/'rule_ops.py')!=u['utility_sha256']:raise ValueError('Numerical utility changed')
spec=importlib.util.spec_from_file_location('test_disjoint_source',folder/'test_model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
start=time.monotonic();suite=unittest.defaultTestLoader.loadTestsFromModule(m);r=unittest.TextTestRunner(verbosity=2).run(suite)
checks=dict(passed=r.wasSuccessful(),tests=r.testsRun,errors=len(r.errors),failures=len(r.failures),seconds=time.monotonic()-start,
    scope='tiny role-separation/semantic/numerical/isolation engineering checks, not score evidence')
if not checks['passed']:raise SystemExit(1)
write(folder/'READY.json',dict(root_independent_checks=checks,
    sources={n:sha(folder/n) for n in ('model.py','rule_ops.py','test_model.py','METHOD.md')},utility_provenance=u))
print(checks)
