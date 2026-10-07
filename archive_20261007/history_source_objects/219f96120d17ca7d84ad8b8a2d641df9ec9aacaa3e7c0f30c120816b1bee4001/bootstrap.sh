#!/bin/bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
sudo -n apt-get update
sudo -n apt-get install -y python3.10-venv
python3 -m venv /home/ubuntu/ai_gt_gpu_20261003_venv
PY=/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python
"$PY" -m pip install --upgrade pip
"$PY" -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install numpy scipy pandas scikit-learn psutil
"$PY" -m pip freeze > /home/ubuntu/ai_gt_gpu_20261003/requirements.resolved.txt
"$PY" -c 'import torch; assert torch.cuda.is_available(); x=torch.randn(32,32,device="cuda"); print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),float((x@x.T).sum())); torch.cuda.synchronize()'
printf 'completed\n' > /home/ubuntu/ai_gt_gpu_20261003/BOOTSTRAP_COMPLETED
