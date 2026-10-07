from pathlib import Path
import json,statistics
p=Path('/home/ubuntu/ai_gt_gpu_20261003/anchored_residual_v1/results/COMPLETED.json'); d=json.loads(p.read_text())
for s in [500,1000,1500,2000]:
 r=[x for x in d['rows'] if x['step']==s]
 print(s,'parent',statistics.mean(x['parent_held']['local_score'] for x in r),'resid',statistics.mean(x['residual_held']['local_score'] for x in r),'delta',statistics.mean(x['residual_held']['local_score']-x['parent_held']['local_score'] for x in r))
