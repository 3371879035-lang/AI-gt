import sys
sys.path.insert(0, r'D:\\AI+钢铁\\research\\gpu_breakthrough_20261003')
import remote
root='/home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1/strict_v1'
remote.run(f"cd {root} && echo 'gpu:' && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader && find fold* -name TRAIN_COMPLETED.json | sort | wc -l && find fold* -name FAILED.json | sort -print",timeout=60)
