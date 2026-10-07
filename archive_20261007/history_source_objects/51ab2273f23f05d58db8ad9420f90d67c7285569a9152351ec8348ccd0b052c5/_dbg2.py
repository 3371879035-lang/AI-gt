import numpy as np, json
from pathlib import Path
Z=Path("Z:/")
FOLDS={f:np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
       for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                     ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                     ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
print({f:len(FOLDS[f]) for f in FOLDS})
n_npy=0; n_dev=0; n_shape=0
for dd in sorted(Z.joinpath("research").iterdir()):
    if not dd.is_dir(): continue
    for q in sorted(dd.glob("*.npy")):
        n_npy+=1
        bn=q.name
        if not any(("dev%d"%i) in bn for i in range(3)): continue
        n_dev+=1
        base=bn
        for i in range(3): base=base.replace("dev%d"%i,"dev*")
        fs={}
        for f in FOLDS:
            p=dd/base.replace("*",f)
            if p.exists(): fs[f]=np.load(str(p))
        if len(fs)==3:
            ok=all(np.asarray(v).shape==(len(FOLDS[f]),) for f,v in fs.items())
            print(" ",bn,"->",{k:np.asarray(v).shape for k,v in fs.items()},"shapeok",ok) if n_dev<=6 else None
            if ok: n_shape+=1
print("npy",n_npy,"dev-named",n_dev,"passing-shape",n_shape)