import json,sys,time
from pathlib import Path
sys.path.insert(0,'D:\\AI+钢铁\\research\\gpu_breakthrough_20261003\\model_dream_cycle_v1')
from research_worker import validate_job
job=json.loads(Path(sys.argv[1]).read_text()); freeze=json.loads(Path(sys.argv[2]).read_text()); m=json.loads(Path(sys.argv[3]).read_text())
validate_job(job,Path(sys.argv[1]),freeze,m)
out=Path(job['output']); assert not out.exists(); out.mkdir(parents=True,exist_ok=False)
(out/'OWNERSHIP.json').write_text(json.dumps(dict(passed=True,worker_created_output=True,training_updates=0)))
time.sleep(.2)
