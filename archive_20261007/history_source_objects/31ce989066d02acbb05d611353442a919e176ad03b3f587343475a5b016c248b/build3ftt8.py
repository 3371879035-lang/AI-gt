"""Build FT-family tickets from the 8-seed runs: reads averaged shard preds, w from argv.
   iron = (1-w)*inc + w*(P - (mean(P)-mean(inc))) ; time column = byte-identical to the 96.5146 ticket."""
import numpy as np, csv, io, json, zipfile, hashlib, sys
from pathlib import Path
KIT=Path(r'Z:\REPRO_KIT_POOL141'); OUT=Path(r'D:\AI+钢铁1')
tag=sys.argv[1]; w=float(sys.argv[2]); nsh=int(sys.argv[3]) if len(sys.argv)>3 else 4
inc=np.array([float(x) for x in (KIT/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
idsE=[str(x) for x in json.loads((KIT/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))]
Ps=[np.load(r'Z:\GPU_KIT\ftt8_shard%d.npy'%i) for i in range(nsh)]
P=np.mean(Ps,0); assert P.shape==(322,2)
rd=list(csv.reader(io.StringIO(zipfile.ZipFile(OUT/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))
assert [r[0] for r in rd[1:]]==idsE
best_time=np.array([float(r[2]) for r in rd[1:]])
c=P[:,0]-(P[:,0].mean()-inc.mean()); iron=(1-w)*inc+w*c
assert len(iron)==322 and np.isfinite(iron).all() and (iron>0).all()
csvtxt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(idsE,iron,best_time))
q=OUT/("%s_result.csv"%tag); q.write_text(csvtxt,encoding="utf-8",newline="")
z=OUT/("求放过_%s_bf_tap_predict_round2.zip"%tag)
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
z2=OUT/("求放过_%s_verify_bf_tap_predict_round2.zip"%tag)
with zipfile.ZipFile(z2,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
h=hashlib.sha256(z.read_bytes()).hexdigest()
print("%s w=%.2f | iron mean %.3f max|d|=%.3f corr=%.5f | zip %s | inner %s | deterministic %s | rows %d"%(
    tag,w,iron.mean(),np.abs(iron-inc).max(),np.corrcoef(iron,inc)[0,1],h,
    hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest(), h==hashlib.sha256(z2.read_bytes()).hexdigest(), len(iron)))
