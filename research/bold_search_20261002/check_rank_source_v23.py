import importlib
import sys
import unittest
from common import ROOT,read,write,sha
source=ROOT/'rank_geometry_v23';sys.path.insert(0,str(source))
for name,h in read(source/'DEPENDENCIES.json').items():
    if sha(source/name)!=h:raise ValueError('Actual V22 dependency changed')
suite=unittest.defaultTestLoader.loadTestsFromName('test_rank')
r=unittest.TextTestRunner(verbosity=1).run(suite)
if not r.wasSuccessful():raise SystemExit(1)
write(source/'READY.json',dict(root_independent_checks=dict(passed=True,tests=r.testsRun),sources={p.name:sha(p) for p in source.glob('*.py')},no_official_training_started=True))
