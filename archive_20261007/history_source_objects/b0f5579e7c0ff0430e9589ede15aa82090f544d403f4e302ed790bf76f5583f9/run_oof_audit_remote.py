import sys
sys.path.insert(0, r'D:\\AI+钢铁\\research\\gpu_breakthrough_20261003')
import remote
root='/home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1'
cmd=(f'cd {root} && /home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B oof_audit.py '
     f'--run {root}/run_v2 --features {root}/train_features.csv --samples {root}/train_samples.csv --runtime-dir {root}/runtime')
remote.run(cmd,timeout=180)
