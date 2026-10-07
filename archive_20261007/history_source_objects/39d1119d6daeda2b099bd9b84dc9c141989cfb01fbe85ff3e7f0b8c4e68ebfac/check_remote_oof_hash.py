import sys
sys.path.insert(0, r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
import remote
remote.run("sha256sum /home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1/oof_operator.py; grep -n 'def hard_metrics' -A4 /home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1/oof_operator.py",timeout=60)
