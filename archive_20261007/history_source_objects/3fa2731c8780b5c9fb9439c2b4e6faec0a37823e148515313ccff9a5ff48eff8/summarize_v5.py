from pathlib import Path
import json,statistics
base=Path('/home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v5/phase/run2')
for name in ['learned_L500','fixed_product_Lpairs','fixed_spline_residual_Lpairs']:
 rows=[]
 for fi in range(3):
  p=base/f'fold{fi}'/name/'RESULT.json'
  if p.exists(): rows.append(json.loads(p.read_text()))
 if rows:
  print(name, len(rows), 'parent',statistics.mean(x['parent_held_metrics']['local_score'] for x in rows),'resid',statistics.mean(x['residual_held_metrics']['local_score'] for x in rows),'delta',statistics.mean(x['residual_held_metrics']['local_score']-x['parent_held_metrics']['local_score'] for x in rows))
