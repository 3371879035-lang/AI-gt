import sys
from pathlib import Path
sys.path.insert(0, r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
import remote

ROOT = '/home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1'
cmd = (f"cd {ROOT} && "
       "/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -m py_compile "
       "oof_operator.py runtime/operator_engine.py runtime/state_tools.py runtime/mixed_operator.py && "
       "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")
remote.run(cmd, timeout=90)
run = (f"cd {ROOT} && rm -rf run_v3 && mkdir -p run_v3 && "
       "/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B oof_operator.py "
       "--features train_features.csv --samples train_samples.csv --genotypes genotypes "
       "--runtime-dir runtime --output run_v3 --steps 500 --device cuda "
       "> run_v3/STDOUT.log 2> run_v3/STDERR.log & echo $!")
remote.run(run, timeout=30)
