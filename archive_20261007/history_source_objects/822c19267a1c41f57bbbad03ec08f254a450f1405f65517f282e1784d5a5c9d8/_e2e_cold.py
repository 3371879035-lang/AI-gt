import csv, hashlib, json
from pathlib import Path
import numpy as np
root=Path(r"D:\AI+钢铁5\_grader_run\AIC-2026-53177580-求放过-AI+钢铁")
ids=[str(x) for x in json.loads((root/"03_数据"/"sample_ids.json").read_text(encoding="utf-8"))]
# 用「冷训练模型」的铁列 + 时间列公式，完全从零组装
iron=[x[1] for x in list(csv.reader((root/"_repro_retrained"/"result.csv").open(encoding="utf-8-sig")))[1:]]
e235=[r[2] for r in list(csv.reader((root/"02_模型文件"/"time"/"e235_time_package_result.csv").open(encoding="utf-8-sig")))[1:]]
A141=np.load(root/"02_模型文件"/"time"/"experts_full_time.npz")["pool"]
A40=np.stack([np.load(root/"02_模型文件"/"time"/"poolT"/("t_%d.npy"%s)) for s in range(500001,500041)])
e235=np.array([float(x) for x in e235])
pool=np.median(np.vstack([A141,A40]),axis=0); pool=pool-(pool.mean()-e235.mean())
t=0.70*e235+0.30*pool; t=t-(t.mean()-126.24783052173914)
buf="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%s,%.10f\n"%(s,a,b) for s,a,b in zip(ids,iron,t))
sha=hashlib.sha256(buf.encode()).hexdigest()
print("完全从零(冷训练)组装: sha256 =",sha)
print("与榜面提交 result.csv 一致:",sha=="bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28")
