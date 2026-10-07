import numpy as np, json
from pathlib import Path
Z=Path("Z:/"); ART=Path(r"D:\AI+钢铁2\research\20261002_until22\artifacts"); OUT=Z/"GPU_KIT"/"data"
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
d={}
for i,f in enumerate(("dev0","dev1","dev2")):
    with np.load(str(ART/("E235_WarmExpertSharpness__%s"%f)/"predictions.npz")) as z:
        d["dev%d_idx"%i]=z["valid_idx"]; d["dev%d_y"%i]=z["truth"]; d["dev%d_base"%i]=z["pred"]
np.savez_compressed(str(OUT/"yardstick.npz"),**d)
print("yardstick saved:",{k:v.shape for k,v in d.items()})
print("files:",[p.name for p in OUT.iterdir()])