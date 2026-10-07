"""Start only this session's executor hidden; verify no existing owned executor."""
from pathlib import Path
import os,subprocess
from controller import owned_alive,read,PYTHON,ROOT
if owned_alive(read(ROOT/'controller.json')):
    print('Already running verified owned controller; no duplicate')
else:
    cmd=[PYTHON,'-X','utf8','-B',str(ROOT/'runner.py'),'daemon']
    with (ROOT/'logs/controller.log').open('ab') as h:
        p=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
            stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    print('Started owned executor PID',p.pid)
