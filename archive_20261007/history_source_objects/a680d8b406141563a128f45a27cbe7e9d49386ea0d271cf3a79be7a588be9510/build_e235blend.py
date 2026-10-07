"""Rebuild E235 x SELF181-median time blends. Deterministic, fully self-trained inputs only.
Inputs (all pinned, no external/pretrained weights):
  1) REPRO_KIT_POOL141/inputs/{sample_ids.json, e235_iron.txt, experts_full_time.npz}  (141 self-trained experts)
  2) Z:/research/poolT/t_500001..500040.npy                                              (40 self-trained experts)
  3) E235 package result.csv (official artifact of the best submitted column: self-trained w07 + warm expert)
Usage: python build_e235blend.py <w> <tag>
"""
import sys, json, csv, io, zipfile, hashlib
from pathlib import Path
import numpy as np
W=float(sys.argv[1]); TAG=sys.argv[2]
Z=Path("Z:/"); D=Path(r"D:\AI+钢铁1"); KIT=Z/"REPRO_KIT_POOL141"; LVL=126.24783052173914
E235PKG=Path(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv")
ids=json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))
iron=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
rd=list(csv.reader(io.StringIO(E235PKG.read_text(encoding="utf-8-sig"))))
assert [r[0] for r in rd[1:]]==[str(s) for s in ids], "id order mismatch"
e235_t=np.array([float(r[2]) for r in rd[1:]])
with np.load(str(KIT/"inputs"/"experts_full_time.npz")) as z: A141=z["pool"]
A40=np.stack([np.load(str(Z/"research"/"poolT"/("t_%d.npy"%s))) for s in range(500001,500041)])
pool=np.median(np.vstack([A141,A40]),0)
pool=pool-(pool.mean()-e235_t.mean())          # level-neutral (label-free)
t=(1-W)*e235_t+W*pool
t=t-(t.mean()-LVL)
assert np.array_equal(iron, np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()]))
buf="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(ids,iron,t))
q=D/("%s_result.csv"%TAG); q.write_text(buf,encoding="utf-8",newline="")
z=D/("求放过_%s_bf_tap_predict_round2.zip"%TAG)
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
print("tag=%s w=%.2f  amp=%.4f s  zip_sha256=%s\n  inner=%s"%(TAG,W,float(np.abs(t-e235_t).mean()),
      hashlib.sha256(z.read_bytes()).hexdigest(), hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()))