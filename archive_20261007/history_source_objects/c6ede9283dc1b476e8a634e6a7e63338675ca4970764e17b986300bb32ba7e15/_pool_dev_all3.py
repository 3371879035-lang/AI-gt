import numpy as np, json
from pathlib import Path
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"
keys=json.loads((KIT/"inputs"/"expert_keys.json").read_text(encoding="utf-8"))
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
DIRS=[Z/"research"/d/"pool" for d in ("cfgpool","rndpool","xpool","newpool2","newpool4")]
out={}
for f in F:
    cols=[]; miss=[]
    for d_,tag,seed in keys:
        got=None
        for p in DIRS:
            q=p/("%s__%s__%s.npz"%(tag,seed,f))
            if q.exists():
                with np.load(str(q)) as z: got=z["time"]
                break
        if got is None: miss.append((d_,tag,seed)); continue
        cols.append(got)
    print(f,"found",len(cols),"missing",len(miss),miss[:2])
    out[f]=np.stack(cols)
np.savez_compressed(str(Z/"research"/"pool141_dev.npz"),**out)
print("saved with folds:",list(out.keys()),[out[f].shape for f in out])