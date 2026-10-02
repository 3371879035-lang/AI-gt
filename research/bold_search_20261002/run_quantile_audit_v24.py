"""A finite independent audit with recorded identity, no training selection."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import runpy
import traceback
from datetime import datetime
from common import ROOT,write,identity
phase=ROOT/'quantile_origin_v24';lock=phase/'AUDIT.lock'
fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
write(phase/'AUDIT_DRIVER.json',dict(identity=identity(os.getpid()),started=datetime.now().astimezone().isoformat()))
try:
    runpy.run_path(str(ROOT/'audit_quantile_v24.py'),run_name='__main__')
    write(phase/'AUDIT_COMPLETED.json',dict(finished=datetime.now().astimezone().isoformat(),complete=True,no_checkpoint_selection_changed=True))
except Exception:
    write(phase/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()))
    raise
finally:lock.unlink(missing_ok=True)
