import json, hashlib
from pathlib import Path
import numpy as np
W=Path(r"D:\AI+钢铁5\_retrain_all")
MAT=Path(r"D:\AI+钢铁5\复赛提交文档")
TIME=MAT/"02_模型文件/time"
keys=json.loads((TIME/"expert_keys.json").read_text(encoding="utf-8"))
T141=np.vstack([np.load(W/("%s_%s_%s.npy"%(f,v,s))) for f,v,s in keys])
T40=np.vstack([np.load(W/("poolT_base_%d.npy"%s)) for s in range(500001,500041)])
print("重训专家矩阵:",T141.shape,T40.shape)
with np.load(TIME/"experts_full_time.npz") as z: ref141=z["pool"]
ref40=np.stack([np.load(TIME/"poolT"/("t_%d.npy"%s)) for s in range(500001,500041)])
print("与随包冻结预测: 141 max|Δ|=%.3g | 40 max|Δ|=%.3g"%(np.abs(T141-ref141).max(),np.abs(T40-ref40).max()))

ids=[str(x) for x in json.loads((MAT/"03_数据/sample_ids.json").read_text(encoding="utf-8"))]
# 冷训练铁列（来自干净环境冷训练推理结果）
cold=MAT.parent/"_confirm_final"/"AIC-2026-53177580-求放过-AI+钢铁"/"cold_out2"/"result.csv"
iron=[r[1] for r in list(__import__("csv").reader(cold.open(encoding="utf-8-sig")))[1:]]
e=[r[2] for r in list(__import__("csv").reader((TIME/"e235_time_package_result.csv").open(encoding="utf-8-sig")))[1:]]
e235=np.array([float(x) for x in e])
pool=np.median(np.vstack([T141,T40]),0); pool=pool-(pool.mean()-e235.mean())
t=0.70*e235+0.30*pool; t=t-(t.mean()-126.24783052173914)
buf="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%s,%.10f\n"%(s,a,b) for s,a,b in zip(ids,iron,t))
sha=hashlib.sha256(buf.encode()).hexdigest()
print("\n=== 完全从零（冷训练铁模型 + 181 专家全量重训）组装 ===")
print("result.csv sha256:",sha)
print("与榜面提交一致:",sha=="bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28")
