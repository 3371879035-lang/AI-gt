from pathlib import Path
import json
root=Path('/home/ubuntu/ai_gt_gpu_20261003/cross_concept_20261004_v1')
for p in root.rglob('*.json'):
 try:d=json.loads(p.read_text())
 except:continue
 if any(k in d for k in ('local_score','official_score_prediction','candidate','status')):
  print(str(p.relative_to(root)),str({k:d.get(k) for k in ('status','candidate','official_score_prediction','local_score') if k in d})[:400])
