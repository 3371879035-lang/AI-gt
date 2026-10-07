import json
from pathlib import Path
kit = json.loads(Path(r"Z:\research\lineUnion\T5_union29_kit\model\members.json").read_text(encoding="utf-8"))
sset = {(m["tag"], m["seed"]) for m in kit}
import subprocess, sys
sys.path.insert(0, r"Z:\driver")
# rebuild the exact measured set the same way lineUnion.py did
Z = Path("Z:/")
KITS = [Z/"research"/"a4"/"T5_best_r400_kit", Z/"research"/"a5"/"T5_best_r400_kit", Z/"research"/"overnight_a3"/"T5_best_r400_kit",
        Z/"research"/"overnight_20260929_new"/"T5_best_r400_kit", Z/"research"/"overnight_20260929_new"/"T5_best_r6_kit", Z/"research"/"T5_A4best_kit"]
seen, measured = set(), []
for k in KITS:
    for m in json.loads((k/"model"/"members.json").read_text(encoding="utf-8")):
        key = (m["tag"], m["seed"])
        if key in seen: continue
        p = k/"model"/"experts"/m["npz"]
        import numpy as np
        with np.load(p) as z:
            if z["pred"].shape != (322, 2): continue
        seen.add(key); measured.append(key)
print("measured_candidate_set", len(measured), "kit_set", len(sset), "identical:", set(measured) == sset)
print("only_in_measured:", sorted(set(measured) - sset)[:5], "only_in_kit:", sorted(sset - set(measured))[:5])
