import numpy as np, zipfile, csv, io, json, hashlib
from pathlib import Path
B=Path(r'D:\AI+钢铁5'); K=Path(r'D:\AI+钢铁5\cloud_all\root\autodl-tmp\kit')
print("== ① 关键 npy/npz 本地可读性与形状 ==")
for n,exp in [('fttfull_pred.npy',(322,2)),('fttsv_iron_f0.npy',(689,2)),('fttsv8_iron_f2.npy',(688,2)),
              ('fttsL_iron_f0.npy',(689,2)),('fttL_shard3.npy',(322,2)),('ftt8_shard0.npy',(322,2)),
              ('oof_cat_iron.npy',(3,))]:
    p=K/n; a=np.load(p,allow_pickle=True)
    print("   %-22s %-12s 期望 %-10s %s"%(n,str(a.shape),str(exp),"OK" if a.shape==exp or a.shape[0]==exp[0] else "形状异常"))
z=np.load(K/'data'/'yardstick.npz'); print("   yardstick.npz 键:",list(z.files))
print()
print("== ② 提交票复核（322 行 / id 顺序 / time 列逐字节 / 全正） ==")
ids=json.loads((Path(r'D:\AI+钢铁1\REPRO_KIT_POOL141\inputs\sample_ids.json')).read_text(encoding='utf-8'))
ids=[str(x) for x in ids]
ref=list(csv.reader(io.StringIO(zipfile.ZipFile(Path(r'D:\AI+钢铁1\求放过_E235xmed18130_bf_tap_predict_round2.zip')).read('result.csv').decode('utf-8-sig'))))
ref_tv=np.array([float(r[2]) for r in ref[1:]])
for zp in sorted((Path(r'D:\AI+钢铁5\最后两票_三选二')).glob('*.zip'))+sorted(B.glob('*.zip')):
    try:
        zf=zipfile.ZipFile(zp); r=list(csv.reader(io.StringIO(zf.read('result.csv').decode('utf-8-sig'))))
        ir=np.array([float(x[1]) for x in r[1:]]); tv=np.array([float(x[2]) for x in r[1:]])
        print("   %-46s rows=%d ids=%s time_same=%-5s pos=%s"%(zp.name,len(ir),[x[0] for x in r[1:]]==ids,np.array_equal(tv,ref_tv),(ir>0).all()))
    except Exception as e:
        print("   %-46s (非 result.csv 包: %s)"%(zp.name,type(e).__name__))
print()
print("== ③ 归档包可读性 ==")
for t in B.glob('*.tar.gz'):
    import tarfile
    with tarfile.open(t) as tf:
        n=sum(1 for _ in tf)
    print("   %-38s %10d B  成员数 %d"%(t.name,t.stat().st_size,n))
