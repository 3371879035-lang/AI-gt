import joblib, numpy as np
from pathlib import Path
E=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert")
m=joblib.load(E/"e235_model.joblib")
st=m["state"]
for k in ("fit_idx","query_idx"):
    v=st["config"].get(k)
    if isinstance(v,np.ndarray): print("%s: ndarray%s 范围 %s..%s"%(k,v.shape,v.min(),v.max()))
    elif isinstance(v,list): print("%s: list(len=%d) 范围 %s..%s"%(k,len(v),min(v) if v else None,max(v) if v else None))
    else: print("%s: %s"%(k,type(v)))
print("sources:",st["sources"][:4],"...")
print("checkpoints 数:",len(st["checkpoints"]),"epochs:",st["epochs"])
w=m["weights"]; n=sum(int(v.size) for v in w.values())
print("权重张量 %d 个，参数总量 %d（float32/float64）"%(len(w),n))
print("coefficients:",np.round(w["coefficients"],4))
