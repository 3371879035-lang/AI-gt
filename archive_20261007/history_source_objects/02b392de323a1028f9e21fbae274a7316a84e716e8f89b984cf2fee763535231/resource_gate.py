"""A single read-only check before importing torch/scipy; never waits for capacity."""
import os
import json
from datetime import datetime, timezone
from pathlib import Path


def configure_single_thread():
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'


def check_resources():
    import psutil
    available = int(psutil.virtual_memory().available)
    logical = int(psutil.cpu_count(logical=True) or 1)
    busy_percent = float(psutil.cpu_percent(interval=1.0))
    spare = logical*(1-busy_percent/100)
    return dict(checked_utc=datetime.now(timezone.utc).isoformat(),available_bytes=available,
        available_GiB=available/2**30,minimum_available_GiB=5.9,
        logical_cpus=logical,observed_busy_percent=busy_percent,estimated_spare_logical_cpus=spare,
        minimum_spare_logical_cpus=2,passed=bool(available>=5.9*2**30 and spare>=2),
        check_count=1,measurement_seconds=1.0,
        limitation='One sampled CPU measurement; this does not reserve resources or guarantee future load.')


def write_json(path, data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
