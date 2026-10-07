import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from remote import run
script='''import torch,json
results=[]
for threads in [2,8]:
 torch.set_num_threads(threads)
 for fold in range(3):
  p=torch.load('/home/ubuntu/ai_gt_gpu_20261003/study_energy_v2/input_packets/repeat_f'+str(fold)+'_inner.pt',weights_only=True)
  a=(p['fit_y_physical'].log()-p['target_mean'])/p['target_std']
  difference=(a-p['fit_y_z']).abs()
  allowance=64*torch.finfo(torch.float64).eps*(1+p['target_mean'].abs()+p['fit_y_physical'].log().abs())/p['target_std']
  results.append(dict(fold=fold,threads=threads,max_abs_error=float(difference.max()),different_entries=int((difference>0).sum()),all_within_predeclared_FP64_roundoff=bool((difference<=allowance).all())))
print(json.dumps(dict(results=results)))
'''
raw=run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -',script)
(ROOT/'NORMALIZATION_BACKEND_DIAGNOSTIC.json').write_bytes(raw)
