import sys
sys.path.insert(0, r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
import remote
ROOT='/home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1/run_v2'
remote.run(f"cd {ROOT} && if test -f OOF_COMPLETED.json; then echo COMPLETED; tail -n 3 STDOUT.log; elif test -f FAILED.json; then echo FAILED; cat FAILED.json; else echo RUNNING; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; tail -n 3 STDOUT.log; tail -n 5 STDERR.log; fi",timeout=60)
