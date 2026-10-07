import numpy as np, json, csv, io, zipfile, hashlib
from pathlib import Path
K=Path(r'D:\AI+钢铁1\REPRO_KIT_POOL141'); D=Path(r'D:\AI+钢铁1')
E=Path(r'D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv')
P=Path(r'D:\AI+钢铁1\research\poolT'); LVL=126.24783052173914
ids=json.loads((K/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))
iron=np.array([float(x) for x in (K/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
rd=list(csv.reader(io.StringIO(E.read_text(encoding='utf-8-sig'))))
assert [r[0] for r in rd[1:]]==[str(s) for s in ids], "id mismatch"
e235_t=np.array([float(r[2]) for r in rd[1:]])
with np.load(K/'inputs'/'experts_full_time.npz') as z: A141=z['pool']
A40=np.stack([np.load(P/('t_%d.npy'%s)) for s in range(500001,500041)])
print("A141",A141.shape,"A40",A40.shape)
pool=np.median(np.vstack([A141,A40]),0)
pool=pool-(pool.mean()-e235_t.mean())
off=list(csv.reader(io.StringIO(zipfile.ZipFile(D/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))[1:]
T_off=np.array([float(r[2]) for r in off])
print("\n复现 E235xmed18130 (w=0.30, med181):")
for W in (0.20,0.25,0.30,0.35,0.40):
    t=(1-W)*e235_t+W*pool; t=t-(t.mean()-LVL)
    d=np.abs(t-T_off)
    buf="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(ids,iron,t))
    print("  w=%.2f  max|d|=%.3e rms=%.3e  文本sha=%s  %s"%(W,d.max(),np.sqrt((d**2).mean()),
          hashlib.sha256(buf.encode()).hexdigest()[:16], "★ 逐字节一致" if hashlib.sha256(buf.encode()).hexdigest()=="bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28" else ""))
