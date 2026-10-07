import joblib, numpy as np, torch
from pathlib import Path
E=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert")
m=joblib.load(E/"e235_model.joblib")
print("对象类型:",type(m).__name__)
print("属性:",[a for a in dir(m) if not a.startswith("_")][:20])
print("epochs:",getattr(m,"epochs",None))
# 找出所有 torch 参数/张量，统计参数量
def walk(o,path="",depth=0,out=None):
    if out is None: out=[]
    if depth>4: return out
    if isinstance(o,dict):
        for k,v in list(o.items())[:40]: walk(v,path+"/"+str(k),depth+1,out)
    elif isinstance(o,(list,tuple)):
        for i,v in enumerate(o[:20]): walk(v,path+"[%d]"%i,depth+1,out)
    elif isinstance(o,torch.Tensor):
        out.append((path,tuple(o.shape),int(o.numel())))
    elif hasattr(o,"state_dict"):
        walk(o.state_dict(),path+".state_dict",depth+1,out)
    return out
ts=walk(m)
print("\n张量个数:",len(ts),"总参数量:",sum(t[2] for t in ts))
for p,sh,n in ts[:12]: print("   %-42s %-18s %d"%(p,sh,n))
# 查是否存在长度 322 的数组/字典（查表红旗）
def find322(o,path="",depth=0,out=None):
    if out is None: out=[]
    if depth>4: return out
    if isinstance(o,np.ndarray) and o.shape and o.shape[0]==322: out.append((path,o.shape))
    if isinstance(o,dict):
        if len(o)==322: out.append((path+"{dict}",("len",322)))
        for k,v in list(o.items())[:30]: find322(v,path+"/"+str(k),depth+1,out)
    if isinstance(o,(list,tuple)) and len(o)==322: out.append((path,("list",322)))
    return out
print("\n长度恰为 322 的数组/字典:",find322(m) or "无")
