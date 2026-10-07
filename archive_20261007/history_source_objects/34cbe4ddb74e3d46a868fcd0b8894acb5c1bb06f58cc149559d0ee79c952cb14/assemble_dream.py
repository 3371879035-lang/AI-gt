"""Assemble a ticket from a VERIFIED dream candidate (cloud) + current best time column.
Usage: python assemble_dream.py <verify_dir> <tag>
verify_dir must contain verify.json and test_0..2.npy (+ verify.npz)
"""
import sys, json, csv, io, zipfile, hashlib
from pathlib import Path
import numpy as np
Z=Path("Z:/"); D=Path(r"D:\AI+钢铁1"); KIT=Z/"REPRO_KIT_POOL141"; LVL=126.24783052173914
VD=Path(sys.argv[1]); TAG=sys.argv[2]
ids=json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))
inc_iron=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
# current best time column = E235xmed18130 (official 96.5146)
rd=list(csv.reader(io.StringIO(zipfile.ZipFile(D/"求放过_E235xmed18130_bf_tap_predict_round2.zip").read("result.csv").decode("utf-8-sig"))))
assert [r[0] for r in rd[1:]]==[str(s) for s in ids]
best_time=np.array([float(r[2]) for r in rd[1:]])
rep=json.loads((VD/"verify.json").read_text(encoding="utf-8"))
print("verify report:",json.dumps(rep,indent=1))
cols=list(rep.keys())
gains={c:rep[c]["blend_gain"] for c in cols}
ws={c:rep[c]["blend_best_w"] for c in cols}
w=min(ws.values(),key=lambda x:-sum(1 for c in cols if gains[c]>0))  # keep it simple: use the modal best_w
w=ws[cols[0]]
allpos=all(gains[c]>0 for c in cols)
print("best_w=%s all-fold-positive=%s gains=%s"%(w,allpos,gains))
tests=[np.load(str(VD/("test_%d.npy"%i))) for i in range(3)]
print("test shapes:",[t.shape for t in tests])
T=np.mean(tests,0); iron_c=tests[0][:,0] if tests[0].ndim==2 else None
cand=T[:,0] if T.ndim==2 else T
cand=cand-(cand.mean()-inc_iron.mean())
iron_new=(1-w)*inc_iron+w*cand
time_new=best_time-(best_time.mean()-LVL)
csvtxt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(ids,iron_new,time_new))
q=D/("%s_result.csv"%TAG); q.write_text(csvtxt,encoding="utf-8",newline="")
z=D/("求放过_%s_bf_tap_predict_round2.zip"%TAG)
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
z2=D/("求放过_%s_verify_bf_tap_predict_round2.zip"%TAG)
with zipfile.ZipFile(z2,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
print("TAG %s\n zip   %s\n inner %s\n deterministic %s"%(TAG,
  hashlib.sha256(z.read_bytes()).hexdigest(),
  hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest(),
  hashlib.sha256(z.read_bytes()).hexdigest()==hashlib.sha256(z2.read_bytes()).hexdigest()))
print("iron: mean %.3f max|d vs incumbent| %.3f | time mean %.6f"%(iron_new.mean(),np.abs(iron_new-inc_iron).max(),time_new.mean()))