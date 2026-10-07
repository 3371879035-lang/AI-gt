"""Necessary pre-freeze numerical and isolation checks, no official FIT access."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import sys
import time
import unittest
from common import ROOT,write,sha
source=ROOT/'latent_quantile_v24';sys.path.insert(0,str(source))
start=time.monotonic();suite=unittest.TestSuite()
for name in ('test_primitives','test_quantile'):suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
result=unittest.TextTestRunner(verbosity=1).run(suite)
write(source/'READY.json',dict(root_independent_checks=dict(passed=result.wasSuccessful(),tests=result.testsRun),
    sources={p.name:sha(p) for p in source.glob('*.py')},seconds=time.monotonic()-start,official_FIT_read=False,
    scope='weighted conditional posterior/MH/latent scale/label isolation/save-load engineering; no score evidence'))
if not result.wasSuccessful():raise SystemExit(1)
