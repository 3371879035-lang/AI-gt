# 5-family fine weight search (step .01, sum<=.10) on existing OOF artifacts -> 2 tickets
import numpy as np, csv, io, json, zipfile, hashlib, itertools
from pathlib import Path
K=Path(r'D:\AI+钢铁5\kit_from_cloud\kit'); KIT=Path(r'Z:\REPRO_KIT_POOL141'); OUT=Path(r'D:\AI+钢铁1')
inc=np.array([float(x) for x in (KIT/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
idsE=[str(x) for x in json.loads((KIT/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))]
z=np.load(K/'data'/'yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
base=[folds[f'dev{f}_base'][:,0] for f in range(3)]; yv=[folds[f'dev{f}_y'][:,0] for f in range(3)]
inc_dev=[wm(base[f],yv[f]) for f in range(3)]
# --- dev OOF components
dev={}
dev['F2']=[np.load(K/f'fttsv_iron_f{f}.npy')[:,0] for f in range(3)]
dev['F8']=[np.load(K/f'fttsv8_iron_f{f}.npy')[:,0] for f in range(3)]
dev['FL']=[np.load(K/f'fttsL_iron_f{f}.npy')[:,0] for f in range(3)]
dev['C']=[np.load(K/'oof_cat_iron.npy',allow_pickle=True)[f] for f in range(3)]
dev['L']=[np.load(K/'oof_lgb_iron.npy',allow_pickle=True)[f] for f in range(3)]
# --- test-side components (recover C,L exactly from the built tickets)
ref=list(csv.reader(io.StringIO(zipfile.ZipFile(OUT/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))
assert [r[0] for r in ref[1:]]==idsE
best_time=np.array([float(r[2]) for r in ref[1:]])
def rec(tag):
    rd=list(csv.reader(io.StringIO(zipfile.ZipFile(OUT/f'求放过_{tag}_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))
    ir=np.array([float(r[1]) for r in rd[1:]]); return (ir-0.95*inc)/0.05
test={'F2':np.load(K/'fttfull_pred.npy')[:,0],
      'F8':np.mean([np.load(K/f'ftt8_shard{i}.npy')[:,0] for i in range(4)],0),
      'FL':np.mean([np.load(K/f'fttL_shard{i}.npy')[:,0] for i in range(4)],0),
      'C':rec('DREAMCAT05'), 'L':rec('DREAMLGB05')}
names=['F2','F8','FL','C','L']
devsh={k:[dev[k][f]-(dev[k][f].mean()-base[f].mean()) for f in range(3)] for k in names}
testsh={k:test[k]-(test[k].mean()-inc.mean()) for k in names}
print("dev incumbent WMAPE per fold:",["%.5f"%x for x in inc_dev])
rows=[]
for w in itertools.product(range(0,11),repeat=5):
    if sum(w)==0 or sum(w)>10: continue
    ws=[x/100.0 for x in w]; tot=sum(ws)
    g=[inc_dev[f]-wm((1-tot)*base[f]+sum(ws[i]*devsh[names[i]][f] for i in range(5)),yv[f]) for f in range(3)]
    rows.append((min(g),float(np.mean(g)),ws))
rows.sort(key=lambda r:(r[0],r[1]),reverse=True)
print("\n== top10 by min-fold ==")
for r in rows[:10]:
    print("  min %+.5f mean %+.5f | "%(r[0],r[1])+" ".join("%s=%.2f"%(names[i],r[2][i]) for i in range(5) if r[2][i]>0))
cand2=[r for r in rows if r[0]>=0.00002]
cand2.sort(key=lambda r:(r[1],r[0]),reverse=True)
print("\n== top6 by mean (min>=+0.00002) ==")
for r in cand2[:6]:
    print("  min %+.5f mean %+.5f | "%(r[0],r[1])+" ".join("%s=%.2f"%(names[i],r[2][i]) for i in range(5) if r[2][i]>0))
def build(tag,ws):
    tot=sum(ws)
    iron=(1-tot)*inc+sum(ws[i]*testsh[names[i]] for i in range(5))
    assert iron.shape==(322,) and np.isfinite(iron).all() and (iron>0).all()
    txt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(idsE,iron,best_time))
    q=OUT/f'{tag}_result.csv'; q.write_text(txt,encoding='utf-8',newline='')
    z1=OUT/f'求放过_{tag}_bf_tap_predict_round2.zip'; z2=OUT/f'求放过_{tag}_verify_bf_tap_predict_round2.zip'
    for zz in (z1,z2):
        with zipfile.ZipFile(zz,'w',zipfile.ZIP_DEFLATED) as zf: zf.write(q,'result.csv')
    h=hashlib.sha256(z1.read_bytes()).hexdigest()
    print("%-11s %s | max|d|=%.3f corr=%.5f | zip %s | inner %s | deterministic %s"%(
      tag," ".join("%s=%.2f"%(names[i],ws[i]) for i in range(5) if ws[i]>0),
      np.abs(iron-inc).max(),np.corrcoef(iron,inc)[0,1],h,
      hashlib.sha256(zipfile.ZipFile(z1).read('result.csv')).hexdigest(),h==hashlib.sha256(z2.read_bytes()).hexdigest()))
    return h
print("\n== built ==")
hA=build("DREAMFTX09",rows[0][2])
hB=build("DREAMFTX10",cand2[0][2])
json.dump({"A":{"tag":"DREAMFTX09","min":rows[0][0],"mean":rows[0][1],"w":rows[0][2],"sha":hA},
           "B":{"tag":"DREAMFTX10","min":cand2[0][0],"mean":cand2[0][1],"w":cand2[0][2],"sha":hB}},
          open(r'D:\AI+钢铁5\ftx0910.json','w'),indent=1)
