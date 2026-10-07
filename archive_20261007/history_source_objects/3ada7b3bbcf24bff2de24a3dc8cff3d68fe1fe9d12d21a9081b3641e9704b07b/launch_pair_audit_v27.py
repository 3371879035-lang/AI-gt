"""Run the completed-stage audit once, hidden, with recorded own process identity."""
import os
import subprocess
from common import ROOT, PYTHON, read, write, identity, alive
phase=ROOT/'pair_origin_v27'
if not (phase/'REPORT.json').exists() or not read(phase/'PRE_METRIC_GATE.json')['passed']:
    raise RuntimeError('No complete stage; no waiting launcher')
if (phase/'AUDIT_COMPLETED.json').exists() or (phase/'AUDIT_FAILED.json').exists():
    raise RuntimeError('Completed or failed audit requires review, no duplicate')
if (phase/'AUDIT_DRIVER.json').exists():
    if alive(read(phase/'AUDIT_DRIVER.json')['identity']):raise RuntimeError('Audit already active')
    raise RuntimeError('Prior identity needs log diagnosis before recovery')
log=(phase/'audit.log').open('w',encoding='utf8')
process=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(ROOT/'audit_pair_v27.py')],cwd=ROOT,
                         stdout=log,stderr=subprocess.STDOUT,
                         creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
record=dict(identity=identity(process.pid),source_sha256=__import__('common').sha(ROOT/'audit_pair_v27.py'))
write(phase/'AUDIT_DRIVER.json',record)
print(record)
