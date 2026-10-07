"""One read-only diagnostic of this unique failed child; no retry/train imports."""
from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
from remote import run
import runtime_common as c
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
raw=run('python3 -', '''from pathlib import Path
import hashlib,json
p=Path('/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1/research_run_v1/sam_rho005_stdout.log')
b=p.read_bytes()
print(json.dumps(dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),log=b.decode())))
''')
receipt=json.loads(raw.decode('utf-8'))
c.write(HERE/'SAM_CHILD_START_FAILURE_LOG.json',receipt)
print(json.dumps(receipt,ensure_ascii=False,indent=2))
