import csv,numpy as np
p=r'''D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-AI+钢铁-张一涵\_official_audit_reproduced\result.csv'''
rows=list(csv.DictReader(open(p,encoding='utf-8'))); t=np.array([float(x['pred_tap_time_len']) for x in rows]); print(repr(t.mean()),repr(t.sum()),repr(t.mean()-126.24783052173914))
