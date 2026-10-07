import numpy as np, json, zipfile, csv, io
from pathlib import Path
K=Path(r'D:\AI+钢铁1\REPRO_KIT_POOL141'); D=Path(r'D:\AI+钢铁1')
with np.load(K/'inputs'/'experts_full_time.npz') as z:
    print("npz keys:",list(z.files))
    for k in z.files: print("   ",k,z[k].shape,z[k].dtype)
    P=z['pool']
keys=json.loads((K/'inputs'/'expert_keys.json').read_text(encoding='utf-8'))
print("expert_keys 类型:",type(keys),"长度:",len(keys))
print("前3个:",list(keys)[:3] if isinstance(keys,dict) else keys[:3])
off=list(csv.reader(io.StringIO(zipfile.ZipFile(D/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))[1:]
T_off=np.array([float(r[2]) for r in off])
print("官方time列: mean %.9f sd %.6f"%(T_off.mean(),T_off.std()))
E235_MEAN=126.24783052173914
def shift(t): return t-(t.mean()-E235_MEAN)
cands={}
cands['mean']=P.mean(0)
cands['median']=np.median(P,0)
for q in (0.05,0.10,0.20):
    lo,hi=np.quantile(P,[q,1-q],axis=0)
    m=(P>=lo)&(P<=hi)
    cands['trim%.2f'%q]=(P*m).sum(0)/m.sum(0)
cands['midhinge']=0.5*(np.quantile(P,0.25,axis=0)+np.quantile(P,0.75,axis=0))
print("\n候选聚合 vs 官方time列：")
for n,t in cands.items():
    s=shift(t)
    d=np.abs(s-T_off)
    print("  %-10s max|d|=%.6f  rms=%.6f  corr=%.8f  %s"%(n,d.max(),np.sqrt((d**2).mean()),np.corrcoef(s,T_off)[0,1],"★完全一致" if d.max()<1e-9 else ""))
