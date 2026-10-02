"""Launch a completed-stage independent audit once, without a waiting loop."""
import os
import subprocess
from common import ROOT,PYTHON,read,write,identity,alive,sha
phase=ROOT/'embedding_origin_v28'
if not (phase/'REPORT.json').exists() or not read(phase/'PRE_METRIC_GATE.json')['passed']:
    raise RuntimeError('Incomplete actual phase; no waiting launcher')
if any((phase/f).exists() for f in ('AUDIT_COMPLETED.json','AUDIT_FAILED.json')):
    raise RuntimeError('Completed/failed audit needs review, not duplication')
if (phase/'AUDIT_DRIVER.json').exists():
    if alive(read(phase/'AUDIT_DRIVER.json')['identity']):raise RuntimeError('Audit active')
    raise RuntimeError('Previous audit needs identity/log diagnosis')
log=(phase/'audit.log').open('w',encoding='utf8')
p=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(ROOT/'audit_embedding_v28.py')],cwd=ROOT,
                   stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
record=dict(identity=identity(p.pid),source_sha256=sha(ROOT/'audit_embedding_v28.py'))
write(phase/'AUDIT_DRIVER.json',record);print(record)
