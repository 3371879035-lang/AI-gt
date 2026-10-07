import joblib, numpy as np, torch
from pathlib import Path
E=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert")
m=joblib.load(E/"e235_model.joblib")
print("顶层键:",list(m.keys()))
def describe(v,ind=""):
    if isinstance(v,dict):
        print(ind+"dict(%d) keys=%s"%(len(v),list(v.keys())[:8]))
        for k in list(v)[:6]: describe(v[k],ind+"   ")
    elif isinstance(v,(list,tuple)):
        print(ind+"%s(len=%d) 首元素=%s"%(type(v).__name__,len(v),type(v[0]).__name__ if v else "-"))
    elif isinstance(v,np.ndarray):
        print(ind+"ndarray%s %s"%(v.shape,v.dtype))
    elif isinstance(v,torch.Tensor):
        print(ind+"Tensor%s"%(tuple(v.shape),))
    else:
        print(ind+"%s = %s"%(type(v).__name__,str(v)[:60]))
for k,v in m.items():
    print("== %s =="%k); describe(v,"   ")
