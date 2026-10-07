import sys, os, json, csv
sys.path.insert(0,r"Z:\driver")
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
import numpy as np
from _common import t_of
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"
keys=json.loads((KIT/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
print("expert_keys type:",type(keys), len(keys), "sample:",keys[:2] if isinstance(keys,list) else list(keys.items())[:2])
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
DIRS=[Z/"research"/d/"pool" for d in ("cfgpool","rndpool","xpool","newpool2","newpool4")]
miss=0
D={}
for f in ("dev1","dev2"):
    cols=[]; mq=[]
    for d_,tag,seed in keys:
        got=None
        for p in DIRS:
            q=p/("%s__%s__%s.npz"%(tag,seed,f))
            if q.exists():
                with np.load(str(q)) as z: got=z["time"]
                break
        if got is None: miss+=1; mq.append((d_,tag,seed)); continue
        cols.append(got)
    print(f,"rows",len(FOLDS[f]),"experts found",len(cols),"missing",miss, mq[:3])
    D[f]=np.stack(cols)
print("pool dev matrix",D["dev1"].shape,D["dev2"].shape)
np.savez_compressed(str(Z/"research"/"pool141_dev.npz"),**{f:D[f] for f in D})
# trim15 mean per fold
for f in D:
    S=np.sort(D[f],0); k=int(len(S)*0.15); print(f,"trim15 mean %.4f  pool mean %.4f  std %.4f"%(S[k:len(S)-k].mean(),D[f].mean(),D[f].std()))
print("saved Z:\\research\\pool141_dev.npz")