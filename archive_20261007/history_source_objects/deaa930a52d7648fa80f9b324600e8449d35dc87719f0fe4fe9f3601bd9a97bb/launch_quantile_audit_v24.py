"""Launch once only when actual phase ended and resources allow."""
import os
import subprocess
import psutil
from common import ROOT,PYTHON,read,alive,identity
phase=ROOT/'quantile_origin_v24'
if not (phase/'REPORT.json').exists():raise RuntimeError('Actual phase still running')
if alive(read(phase/'DRIVER.json')['identity']):raise RuntimeError('Own driver has not ended')
for name in ('AUDIT.lock','AUDIT_FAILED.json','AUDIT_COMPLETED.json','AUDIT_DRIVER.json'):
    if (phase/name).exists():raise RuntimeError('Existing audit requires reading, not duplicate launch')
cpu=psutil.cpu_percent(interval=.5);free=psutil.virtual_memory().available/2**30
if cpu>=75 or free<=4.5:raise RuntimeError('Protect external workload headroom')
out=(phase/'audit.log').open('a',encoding='utf8');err=(phase/'audit.stderr.log').open('a',encoding='utf8')
process=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(ROOT/'run_quantile_audit_v24.py')],cwd=ROOT,
    stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
print(dict(identity=identity(process.pid),whole_machine_cpu=cpu,free_RAM_GB=free))
