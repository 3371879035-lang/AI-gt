"""Independently rerun tiny source-bound checks before freezing a new stage."""
import os, subprocess, json
from common import ROOT, PYTHON, read, write, sha

for line in ('residual_loss_v5','honest_residual_v5'):
    path=ROOT/line
    script='''import unittest,json,time
s=unittest.defaultTestLoader.loadTestsFromName('test_model')
t=time.monotonic();r=unittest.TextTestRunner(verbosity=1).run(s)
print(json.dumps(dict(tests=r.testsRun,passed=r.wasSuccessful(),failures=len(r.failures),errors=len(r.errors),seconds=time.monotonic()-t)))
raise SystemExit(not r.wasSuccessful())
'''
    result=subprocess.run([str(PYTHON),'-X','utf8','-B','-c',script],cwd=path,
          stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8',errors='replace'))
    proof=json.loads(result.stdout.decode('utf-8').strip().splitlines()[-1])
    author=read(path/'READY.json')
    write(path/'READY.json',dict(**proof,source_sha256=sha(path/'model.py'),
          test_source_sha256=sha(path/'test_model.py'),author_declared_ready=author,
          scope='actual independent tiny engineering rerun, no performance claim'))
    print(line+' '+str(proof))
