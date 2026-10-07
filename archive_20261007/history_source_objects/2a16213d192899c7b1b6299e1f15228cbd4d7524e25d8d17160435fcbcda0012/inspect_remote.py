import json, os
from pathlib import Path
p=Path('/home/ubuntu/ai_gt_gpu_20261003')
print(json.dumps({'completed':(p/'BOOTSTRAP_COMPLETED').exists(),'tail':(p/'bootstrap.log').read_text()[-1600:]}))
