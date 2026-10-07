import sys, hashlib
from pathlib import Path
sys.path.insert(0, r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
import remote
p=Path('oof_stage_v1/oof_operator.py')
print('LOCAL',hashlib.sha256(p.read_bytes()).hexdigest())
dest='/home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1/oof_operator.py'
remote.upload(str(p.resolve()),dest)
remote.run(f'sha256sum {dest}; grep -n "def hard_metrics" -A5 {dest}',timeout=60)
