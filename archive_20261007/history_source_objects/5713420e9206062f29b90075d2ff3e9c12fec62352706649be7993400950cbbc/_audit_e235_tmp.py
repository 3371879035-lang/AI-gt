import csv,json,numpy as np
from pathlib import Path
r=Path(r'''D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-AI+钢铁-张一涵\AIC-2026-53177580-模型文件''')
ids=[str(x) for x in json.loads((r/'inputs/sample_ids.json').read_text())]
rows=list(csv.DictReader((r/'time/e235_time_package_result.csv').open(encoding='utf-8-sig')))
ir=np.array([float(x) for x in (r/'inputs/e235_iron.txt').read_text().split()])
e=np.array([float(x['pred_tap_iron']) for x in rows])
t=np.array([float(x['pred_tap_time_len']) for x in rows])
print('rows',len(rows),'ids_equal', [x['sample_id'] for x in rows]==ids)
print('iron diff max mean',np.max(abs(e-ir)),np.mean(abs(e-ir)), 'equal',np.array_equal(e,ir))
print('e235 t stats',t.min(),t.max(),t.mean())
print('e235 dupids',len(set(x['sample_id'] for x in rows)))
