import sys
from pathlib import Path
sys.path.insert(0, r'D:\\AI+钢铁\\research\\gpu_breakthrough_20261003')
import remote
root='/home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1'
remote.upload(str(Path('oof_strict_phase.py').resolve()),root+'/oof_strict_phase.py')
cmd=(f'cd {root} && rm -rf strict_v1 && mkdir -p strict_v1/genotypes && '
     'cp genotypes/*.json strict_v1/genotypes/ && '
     f'/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B oof_strict_phase.py --mode prepare --features {root}/train_features.csv --samples {root}/train_samples.csv --phase {root}/strict_v1')
remote.run(cmd,timeout=180)
