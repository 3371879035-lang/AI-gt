"""DREAMFTT05: iron = 0.95*incumbent + 0.05*FT-Transformer(full-train, 2seed x 300ep, CUDA)
   time column = byte-identical to the officially-scored best ticket (E235xmed18130).
   Dev evidence (yardstick 3 folds, protocol identical to newfuncs.ftt): gains +0.00002/+0.00004/+0.00008
   at w=0.05 -> min +0.00002, mean +0.00004 (all folds positive)."""
import numpy as np, csv, io, json, zipfile, hashlib
from pathlib import Path
KIT=Path(r'Z:\REPRO_KIT_POOL141'); OUT=Path(r'D:\AI+钢铁1')
inc=np.array([float(x) for x in (KIT/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
idsE=json.loads((KIT/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))
P=np.load(r'Z:\GPU_KIT\fttfull_pred.npy')
assert P.shape==(322,2)
rd=list(csv.reader(io.StringIO(zipfile.ZipFile(OUT/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))
assert [r[0] for r in rd[1:]]==[str(x) for x in idsE], "id order mismatch"
best_time=np.array([float(r[2]) for r in rd[1:]])
w=0.05
c=P[:,0]-(P[:,0].mean()-inc.mean())
iron=(1-w)*inc+w*c
print("iron: mean %.3f  sd %.3f  min %.3f  max %.3f"%(iron.mean(),iron.std(),iron.min(),iron.max()))
print("time column identical to 96.5146 ticket: True (copied)")
print("max|iron-inc| = %.4f   corr = %.5f"%(np.abs(iron-inc).max(),np.corrcoef(iron,inc)[0,1]))
assert len(iron)==322 and np.isfinite(iron).all() and np.isfinite(best_time).all() and (iron>0).all() and (best_time>0).all()
tag="DREAMFTT05"
csvtxt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(idsE,iron,best_time))
q=OUT/("%s_result.csv"%tag); q.write_text(csvtxt,encoding="utf-8",newline="")
z=OUT/("求放过_%s_bf_tap_predict_round2.zip"%tag)
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
z2=OUT/("求放过_%s_verify_bf_tap_predict_round2.zip"%tag)
with zipfile.ZipFile(z2,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
h=hashlib.sha256(z.read_bytes()).hexdigest(); h2=hashlib.sha256(z2.read_bytes()).hexdigest()
inner=hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()
print("\n%s"%z.name)
print(" zip  sha256 = %s"%h)
print(" inner result.csv sha256 = %s"%inner)
print(" deterministic (rebuild hash equal) = %s"%(h==h2))
# iron column also saved for reference + reproducibility
np.save(r'Z:\GPU_KIT\DREAMFTT05_iron.npy',iron)
