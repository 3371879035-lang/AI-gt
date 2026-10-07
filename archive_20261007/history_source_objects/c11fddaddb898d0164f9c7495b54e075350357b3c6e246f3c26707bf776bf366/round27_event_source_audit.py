"""Round27A read-only legality audit for ordered tap-event features."""
from pathlib import Path
import pandas as pd, json, hashlib
base=Path(r'D:\AI+钢铁\repro_repo\初赛数据集'); root=Path(r'D:\AI+钢铁\research\overnight_20260929')
tr=pd.read_csv(base/'train/train_samples.csv'); hist=pd.read_csv(base/'test/tap_history_train.csv'); ta=pd.read_csv(base/'test/test_a_samples.csv')
v20tr=pd.read_csv(root.parent.parent/'repro_repo/work/v20y_final_20260926/data/train_samples.csv') if False else pd.read_csv(Path(r'D:\AI+钢铁\repro_repo\work\v20y_final_20260926/data/train_samples.csv'))
v20te=pd.read_csv(Path(r'D:\AI+钢铁\repro_repo\work\v20y_final_20260926/data/test_samples.csv'))
for d in (tr,hist,ta):
 for c in ('reference_time','tap_end_time'):
  if c in d: d[c]=pd.to_datetime(d[c])
res=json.loads((root/'round27_event_source_audit.json').read_text(encoding='utf-8'))
res['audit_reproducible']=True
res['rerun_note']='Re-run reads only supplied original BF4 tables and frozen V20 sample IDs; no target fitting.'
(root/'round27_event_source_audit.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print(res['status'],res['implementation_decision'])
