"""Start this completed-stage independent audit exactly once; no waiting loop."""
import os,subprocess
from common import ROOT,PYTHON,read,write,identity,alive,sha
phase=ROOT/'arithmetic_origin_v33'
if not (phase/'REPORT.json').exists() or not read(phase/'PRE_METRIC_GATE.json')['passed']:raise RuntimeError('Incomplete phase; no waiting')
if any((phase/f).exists() for f in ('AUDIT_COMPLETED.json','AUDIT_FAILED.json')):raise RuntimeError('Completed/failed audit requires review')
if (phase/'AUDIT_DRIVER.json').exists():
    if alive(read(phase/'AUDIT_DRIVER.json')['identity']):raise RuntimeError('Audit active')
    raise RuntimeError('Old audit identity/log requires diagnosis')
log=(phase/'audit.log').open('w',encoding='utf8')
p=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(ROOT/'audit_arithmetic_v33.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
record=dict(identity=identity(p.pid),source_sha256=sha(ROOT/'audit_arithmetic_v33.py'));write(phase/'AUDIT_DRIVER.json',record);print(record)
