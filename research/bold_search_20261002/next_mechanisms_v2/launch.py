"""Start only this finite driver in the background; never duplicate it."""
import os
import subprocess
from common import ROOT,PYTHON,read,identity,alive
if (ROOT/'REPORT.json').exists():
    raise RuntimeError('Finite phase already completed; review before a new phase')
if (ROOT/'DRIVER.json').exists() and alive(read(ROOT/'DRIVER.json')['identity']):
    raise RuntimeError('Recorded driver already alive')
if (ROOT/'DRIVER.lock').exists():
    raise RuntimeError('Retained lock requires identity/log diagnosis')
out=(ROOT/'driver.log').open('a',encoding='utf-8')
err=(ROOT/'driver.stderr.log').open('a',encoding='utf-8')
process=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(ROOT/'controller.py'),'run'],cwd=ROOT,
                         stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
print(identity(process.pid))
