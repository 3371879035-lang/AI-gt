import sys
sys.path.insert(0, r'D:\\AI+钢铁\\research\\gpu_breakthrough_20261003')
import remote
root='/home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1'; remote.upload(r'D:\\AI+钢铁\\research\\cross_project_diagnosis_20261004\\new_method_v1\\operator_learning\\oof_strict_audit.py',root+'/oof_strict_audit.py')
remote.run(f'cd {root} && /home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B oof_strict_audit.py --phase {root}/strict_v1 --runtime-dir {root}/runtime',timeout=180)
