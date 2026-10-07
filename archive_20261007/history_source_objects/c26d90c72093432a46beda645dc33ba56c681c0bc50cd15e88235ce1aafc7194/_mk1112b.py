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
sh=lambda p,b: p-(p.mean()-b.mean())
ref=list(csv.reader(io.StringIO(zipfile.ZipFile(OUT/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))
best_time=np.array([float(r[2]) for r in ref[1:]]); ref_ir=np.array([float(r[1]) for r in ref[1:]])
def build(tag,w2,w8):
    g=[]
    for f in range(3):
        p=(1-w2-w8)*base[f]+w2*sh(F2d[f],base[f])+w8*sh(F8d[f],base[f]); g.append(incd[f]-wm(p,yv[f]))
    iron=(1-w2-w8)*inc+w2*sh(F2t,inc)+w8*sh(F8t,inc)
    assert iron.shape==(322,) and np.isfinite(iron).all() and (iron>0).all()
    txt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(idsE,iron,best_time))
    q=OUT/f'{tag}_result.csv'; q.write_text(txt,encoding='utf-8',newline='')
    z1=OUT/f'求放过_{tag}_bf_tap_predict_round2.zip'; z2=OUT/f'求放过_{tag}_verify_bf_tap_predict_round2.zip'
    for zz in (z1,z2):
        with zipfile.ZipFile(zz,'w',zipfile.ZIP_DEFLATED) as zf: zf.write(q,'result.csv')
    h=hashlib.sha256(z1.read_bytes()).hexdigest()
    print("%-11s F2=%.2f F8=%.2f (tot %.2f) | dev min %+.5f mean %+.5f [%.5f %.5f %.5f] | max|d|=%.3f | zip %s" % (
      tag,w2,w8,w2+w8,min(g),np.mean(g),g[0],g[1],g[2],np.abs(iron-inc).max(),h))
    print("            inner %s | det %s | time_identical %s | rows %d"%(
      hashlib.sha256(zipfile.ZipFile(z1).read('result.csv')).hexdigest(),
      h==hashlib.sha256(z2.read_bytes()).hexdigest(), np.array_equal(np.array([float(r[2]) for r in list(csv.reader(io.StringIO(zipfile.ZipFile(z1).read('result.csv').decode('utf-8-sig'))))[1:]]),best_time),len(iron)))
    return h
print("== 最终两个新候选 ==")
h1=build("DREAMFTX11",0.06,0.03)
h2=build("DREAMFTX12",0.08,0.04)
json.dump({"DREAMFTX11":{"wF2":0.06,"wF8":0.03,"sha":h1},"DREAMFTX12":{"wF2":0.08,"wF8":0.04,"sha":h2}},open(r'D:\AI+钢铁5\ftx1112.json','w'),indent=1)
