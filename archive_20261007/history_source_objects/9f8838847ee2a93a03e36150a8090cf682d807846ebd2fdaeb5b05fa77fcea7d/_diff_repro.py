import zipfile,csv,io,json
from pathlib import Path
import numpy as np
D=Path(r'D:\AI+钢铁1')
def rows(b):
    return list(csv.reader(io.StringIO(b.decode('utf-8-sig'))))[1:]
kit=rows(Path(r'D:\AI+钢铁5\_repro_out.csv').read_bytes())
off=rows(zipfile.ZipFile(D/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv'))
print("行数 kit=%d off=%d"%(len(kit),len(off)))
print("id 相同:",[r[0] for r in kit]==[r[0] for r in off])
di=[(i,a[1],b[1]) for i,(a,b) in enumerate(zip(kit,off)) if a[1]!=b[1]]
dt=[(i,a[2],b[2]) for i,(a,b) in enumerate(zip(kit,off)) if a[2]!=b[2]]
print("iron 字符串不同行数:",len(di), di[:3])
print("time 字符串不同行数:",len(dt), dt[:3])
ki=np.array([float(r[1]) for r in kit]); oi=np.array([float(r[1]) for r in off])
kt=np.array([float(r[2]) for r in kit]); ot=np.array([float(r[2]) for r in off])
print("iron 数值最大差 %.3e | time 数值最大差 %.3e | time 均值 %.9f vs %.9f"%(np.abs(ki-oi).max(),np.abs(kt-ot).max(),kt.mean(),ot.mean()))
print()
rf=D/'REPRO_E235_FRESH'
print("=== REPRO_E235_FRESH/VERIFICATION.json ===")
print((rf/'VERIFICATION.json').read_text(encoding='utf-8'))
z=zipfile.ZipFile(rf/'求放过_bf_tap_predict_round2.zip')
raw=z.read('result.csv')
print("REPRO_E235_FRESH zip 内 result.csv sha256:",__import__('hashlib').sha256(raw).hexdigest())
print("与官方96.5146票相同:",raw==zipfile.ZipFile(D/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv'))
print("与 assemble 输出相同:",raw==Path(r'D:\AI+钢铁5\_repro_out.csv').read_bytes())
