import sys, subprocess
from pathlib import Path
sys.path.insert(0, r'D:\\AI+钢铁\\research\\gpu_breakthrough_20261003')
import remote
src=remote.HOST+':/home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1/run_v2'
dst=Path('remote_oof_v2'); dst.mkdir(exist_ok=True)
subprocess.run(['scp',*remote.SSH_OPTIONS,'-r',src,str(dst)],check=True)
print('downloaded',dst)
