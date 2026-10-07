from pathlib import Path
p=Path('/home/ubuntu/ai_gt_gpu_20261003')
print('bootstrap_completed',(p/'BOOTSTRAP_COMPLETED').exists())
print((p/'bootstrap.log').read_text()[-2100:])
