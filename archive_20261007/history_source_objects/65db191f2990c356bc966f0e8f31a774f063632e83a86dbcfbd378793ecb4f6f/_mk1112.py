# F2/F8 two-family scan (step .01) -> pick 2 distinct NEW leverage points -> build tickets
import numpy as np, csv, io, json, zipfile, hashlib
from pathlib import Path
K=Path(r'D:\AI+钢铁5\kit_from_cloud\kit'); KIT=Path(r'Z:\REPRO_KIT_POOL141'); OUT=Path(r'D:\AI+钢铁1')
inc=np.array([float(x) for x in (KIT/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
idsE=[str(x) for x in json.loads((KIT/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))]
z=np.load(K/'data'/'yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
base=[folds[f'dev{f}_base'][:,0] for f in range(3)]; yv=[folds[f'dev{f}_y'][:,0] for f in range(3)]
incd=[wm(base[f],yv[f]) for f in range(3)]
F2d=[np.load(K/f'fttsv_iron_f{f}.npy')[:,0] for f in range(3)]
F8d=[np.load(K/f'fttsv8_iron_f{f}.npy')[:,0] for f in range(3)]
F2t=np.load(K/'fttfull_pred.npy')[:,0]; F8t=np.mean([np.load(K/f'ftt8_shard{i}.npy')[:,0] for i in range(4)],0)
def shifted(p,b): return p-(p.mean()-b.mean())
def gain(w2,w8):
    g=[]
    for f in range(3):
        p=(1-w2-w8)*base[f]+w2*shifted(F2d[f],base[f])+w8*shifted(F8d[f],base[f])
        g.append(incd[f]-wm(p,yv[f]))
    return min(g),float(np.mean(g))
rows=[]
for i in range(0,21):
    for j in range(0,21):
        w2,w8=i/100,j/100
        if w2+w8<=0 or w2+w8>0.20001: continue
        mn,mean=gain(w2,w8); rows.append((mn,mean,w2,w8))
rows.sort(key=lambda r:(r[0],r[1]),reverse=True)
print("== 前沿(按 min 排序, 前12) ==")
for r in rows[:12]: print("  min %+.5f mean %+.5f | F2=%.2f F8=%.2f (tot %.2f)"%(r[0],r[1],r[2],r[3],r[2]+r[3]))
strong=[r for r in rows if r[0]>=0.00003]
strong_by_mean=sorted(strong,key=lambda r:(r[1],-r[2]-r[3]),reverse=True)
strong_by_lev=sorted(strong,key=lambda r:(r[2]+r[3],r[1]),reverse=True)
A=strong_by_mean[0]; B=strong_by_lev[0]
print("\nA(最高mean, min>=3e-5): min %+.5f mean %+.5f F2=%.2f F8=%.2f"%(A[0],A[1],A[2],A[3]))
print("B(最高杠杆, min>=3e-5): min %+.5f mean %+.5f F2=%.2f F8=%.2f"%(B[0],B[1],B[2],B[3]))
ref=list(csv.reader(io.StringIO(zipfile.ZipFile(OUT/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))
best_time=np.array([float(r[2]) for r in ref[1:]])
def build(tag,w2,w8):
    iron=(1-w2-w8)*inc+w2*shifted(F2t,inc)+w8*shifted(F8t,inc)
    assert iron.shape==(322,) and np.isfinite(iron).all() and (iron>0).all()
    txt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(idsE,iron,best_time))
    q=OUT/f'{tag}_result.csv'; q.write_text(txt,encoding='utf-8',newline='')
    z1=OUT/f'求放过_{tag}_bf_tap_predict_round2.zip'; z2=OUT/f'求放过_{tag}_verify_bf_tap_predict_round2.zip'
    for zz in (z1,z2):
        with zipfile.ZipFile(zz,'w',zipfile.ZIP_DEFLATED) as zf: zf.write(q,'result.csv')
    h=hashlib.sha256(z1.read_bytes()).hexdigest()
    print("%-11s F2=%.2f F8=%.2f (tot %.2f) | max|d|=%.3f | zip %s | inner %s | det %s | rows %d"%(
      tag,w2,w8,w2+w8,np.abs(iron-inc).max(),h,hashlib.sha256(zipfile.ZipFile(z1).read('result.csv')).hexdigest(),
      h==hashlib.sha256(z2.read_bytes()).hexdigest(),len(iron)))
    return h
print("\n== built (2 NEW candidates) ==")
hA=build("DREAMFTX11",A[2],A[3]); hB=build("DREAMFTX12",B[2],B[3])
json.dump({"DREAMFTX11":{"wF2":A[2],"wF8":A[3],"min":A[0],"mean":A[1],"sha":hA},
           "DREAMFTX12":{"wF2":B[2],"wF8":B[3],"min":B[0],"mean":B[1],"sha":hB}},open(r'D:\AI+钢铁5\ftx1112.json','w'),indent=1)
