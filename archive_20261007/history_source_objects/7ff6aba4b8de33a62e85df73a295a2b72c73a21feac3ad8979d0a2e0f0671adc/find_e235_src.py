import numpy as np, glob, os
from pathlib import Path
tgt=np.array([float(x) for x in Path(r"Z:\REPRO_KIT_POOL141\inputs\e235_iron.txt").read_text(encoding="utf-8").split()])
print("target n=%d mean=%.4f"%(len(tgt),tgt.mean()))
hits=[]
roots=[r"Z:\research", r"D:\AI+钢铁2\research", r"Z:\repro_repo\work"]
for R in roots:
    if not os.path.exists(R): continue
    for q in glob.glob(os.path.join(R,"**","*.npy"),recursive=True):
        try: a=np.load(q,allow_pickle=True)
        except Exception: continue
        if not hasattr(a,"shape") or a.size==0: continue
        af=np.asarray(a,dtype=float).ravel() if a.dtype.kind in "fiu" else None
        if af is None or af.size!=322: continue
        if np.allclose(np.sort(af),np.sort(tgt),atol=1e-9) or np.allclose(af,tgt,atol=1e-9):
            hits.append(q)
print("MATCHES:",len(hits))
for h in hits[:20]: print(" ",h)