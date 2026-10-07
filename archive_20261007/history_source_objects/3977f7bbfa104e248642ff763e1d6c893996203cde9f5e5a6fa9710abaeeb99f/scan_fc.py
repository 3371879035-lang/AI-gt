from pathlib import Path
import json
root=Path('/home/ubuntu/ai_gt_gpu_20261003/feature_contrastive_v1_research_v1')
for p in root.rglob('RESULT.json'):
 try:d=json.loads(p.read_text())
 except:continue
 print(str(p.relative_to(root)), {k:d.get(k) for k in ('status','candidate','official_score_prediction','local_score','steps','arm') if k in d})
