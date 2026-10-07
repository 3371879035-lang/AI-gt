from pathlib import Path
import json
root=Path('/home/ubuntu/ai_gt_gpu_20261003')
for p in root.rglob('*.json'):
 try:
  d=json.loads(p.read_text())
 except: continue
 if isinstance(d,dict) and any(k in d for k in ('candidate','official_score_prediction','status','action')):
  s=str({k:d.get(k) for k in ('status','candidate','official_score_prediction','action') if k in d})
  if 'COMPLETED' in s or d.get('candidate') is True or d.get('action'):
   print(str(p.relative_to(root)),s[:300])
