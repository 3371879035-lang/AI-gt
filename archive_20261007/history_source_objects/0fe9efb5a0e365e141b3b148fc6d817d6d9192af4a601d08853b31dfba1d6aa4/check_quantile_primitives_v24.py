"""Check numerical prerequisites only; no model, official FIT or candidate."""
import sys
import unittest
from common import ROOT,write,sha
source=ROOT/'latent_quantile_primitives_v24';sys.path.insert(0,str(source))
r=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromName('test_primitives'))
if not r.wasSuccessful():raise SystemExit(1)
write(ROOT/'LATENT_QUANTILE_PRIMITIVE_GATE.json',dict(passed=True,tests=r.testsRun,
    sources={p.name:sha(p) for p in source.glob('*.py')},primary='https://www.b.kobe-u.ac.jp/papers_files/2009_02.pdf',
    scope='Weighted correlated leaf algebra and median augmentation numerical prerequisites only',
    full_model_implemented=False,full_model_frozen=False,training_started=False,official_FIT_read=False,new_submission_created=False))
