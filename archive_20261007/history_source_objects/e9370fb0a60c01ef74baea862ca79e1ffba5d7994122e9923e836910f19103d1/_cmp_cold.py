import csv, hashlib
from pathlib import Path
import numpy as np
root=Path(r"D:\AI+钢铁5\_grader_run\AIC-2026-53177580-求放过-AI+钢铁")
def col(p, idx=1):
    r=list(csv.reader(Path(p).open(encoding="utf-8-sig")))[1:]
    return np.array([float(x[idx]) for x in r]), [x[0] for x in r]
frozen=np.array([float(x) for x in (root/"03_数据"/"e235_iron.txt").read_text(encoding="utf-8").split()])
ship,_=col(root/"_repro_iron"/"result.csv")
retr,_=col(root/"_repro_retrained"/"result.csv")
for nm,v in (("随包模型推理",ship),("冷训练模型推理",retr)):
    d=np.abs(v-frozen)
    n10=sum(1 for a,b in zip(("%.10f"%x for x in v),("%.10f"%x for x in frozen)) if a!=b)
    print("%-8s max|Δ|=%.6g  mean|Δ|=%.6g  10位小数不同行数=%d/322"%(nm,d.max(),d.mean(),n10))
print()
# 冷训练模型文件 vs 随包模型文件
import hashlib
for f in ("02_模型文件/iron/pipeline.joblib","_retrained/pipeline.joblib"):
    p=root/f
    print("%-34s %s  %.0f B"%(f,hashlib.sha256(p.read_bytes()).hexdigest()[:32],p.stat().st_size))
