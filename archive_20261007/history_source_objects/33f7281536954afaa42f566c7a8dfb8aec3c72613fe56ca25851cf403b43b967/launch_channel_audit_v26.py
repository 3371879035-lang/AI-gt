"""Run only the completed V26 audit, never duplicate/recover blindly."""
import os
import subprocess
from common import ROOT,PYTHON,read,write,alive,identity
p=ROOT/'channel_origin_v26'
if not (p/'REPORT.json').exists() or not read(p/'PRE_METRIC_GATE.json')['passed']:raise ValueError('Complete blind pre-truth gate')
if (p/'AUDIT_COMPLETED.json').exists():raise RuntimeError('Already complete')
if (p/'AUDIT_FAILED.json').exists():raise RuntimeError('Diagnose previous audit failure')
if (p/'AUDIT_DRIVER.json').exists():
    if alive(read(p/'AUDIT_DRIVER.json')['identity']):raise RuntimeError('Recorded audit alive')
    raise RuntimeError('Recorded ended audit must be diagnosed before recovery')
out=(p/'audit.log').open('w',encoding='utf8');err=(p/'audit.stderr.log').open('w',encoding='utf8')
proc=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(ROOT/'audit_channel_v26.py')],cwd=ROOT,stdout=out,stderr=err,
    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
record=dict(identity=identity(proc.pid));write(p/'AUDIT_DRIVER.json',record)
print(record)
