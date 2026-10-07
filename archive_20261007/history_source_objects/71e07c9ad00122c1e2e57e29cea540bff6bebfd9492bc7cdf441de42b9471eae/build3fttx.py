"""DREAMFTX08: iron = 0.92*inc + 0.06*shift(F2) + 0.02*shift(F8)
   F2 = FT-Transformer 2seed(11,22) full-train CUDA ; F8 = mean of 4 shards = 8 seeds(11..88)
   Dev evidence (yardstick 3 folds, identical protocol): min +0.00003 / mean +0.00006 (all folds positive).
   time column = byte-identical to the officially scored 96.5146 ticket."""
import numpy as np, csv, io, json, zipfile, hashlib
from pathlib import Path
KIT=Path(r'Z:\REPRO_KIT_POOL141'); OUT=Path(r'D:\AI+钢铁1')
inc=np.array([float(x) for x in (KIT/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
idsE=[str(x) for x in json.loads((KIT/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))]
F2=np.load(r'Z:\GPU_KIT\fttfull_pred.npy')[:,0]
F8=np.mean([np.load(r'Z:\GPU_KIT\ftt8_shard%d.npy'%i)[:,0] for i in range(4)],0)
rd=list(csv.reader(io.StringIO(zipfile.ZipFile(OUT/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))
assert [r[0] for r in rd[1:]]==idsE
best_time=np.array([float(r[2]) for r in rd[1:]])
w2,w8=0.06,0.02; tot=w2+w8
iron=(1-tot)*inc + w2*(F2-(F2.mean()-inc.mean())) + w8*(F8-(F8.mean()-inc.mean()))
assert iron.shape==(322,) and np.isfinite(iron).all() and (iron>0).all()
tag="DREAMFTX08"
csvtxt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(idsE,iron,best_time))
q=OUT/("%s_result.csv"%tag); q.write_text(csvtxt,encoding="utf-8",newline="")
z=OUT/("求放过_%s_bf_tap_predict_round2.zip"%tag)
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
z2=OUT/("求放过_%s_verify_bf_tap_predict_round2.zip"%tag)
with zipfile.ZipFile(z2,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
h=hashlib.sha256(z.read_bytes()).hexdigest()
print("%s: iron mean %.3f max|d|=%.3f corr=%.5f | zip %s | inner %s | deterministic %s"%(
  tag,iron.mean(),np.abs(iron-inc).max(),np.corrcoef(iron,inc)[0,1],h,
  hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest(),
  h==hashlib.sha256(z2.read_bytes()).hexdigest()))
np.save(r'Z:\GPU_KIT\DREAMFTX08_iron.npy',iron)
