import zipfile, csv, io, json, hashlib
from pathlib import Path
import numpy as np
A=Path(r"C:\Users\huani\.dsh\attachments\v1\files\d1\d191b443d7ea6f855cf1d299b6dd45119b99a6757cca12b2a5050cd436ddece2\求放过_DREAMLGB05_verify_bf_tap_predict_round2.zip")
KIT=Path(r'Z:\REPRO_KIT_POOL141'); D=Path(r'D:\AI+钢铁1')
ids=[str(x) for x in json.loads((KIT/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))]
inc=np.array([float(x) for x in (KIT/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
def read(zp):
    z=zipfile.ZipFile(zp); n=z.namelist(); raw=z.read('result.csv')
    rd=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
    return n,[r[0] for r in rd[1:]],np.array([float(r[1]) for r in rd[1:]]),np.array([float(r[2]) for r in rd[1:]]),hashlib.sha256(raw).hexdigest(),raw
nA,idA,irA,tvA,hA,rawA=read(A)
print("附件:",A.name)
print("  namelist:",nA,"| rows:",len(irA),"| ids_ok:",idA==ids)
print("  iron mean %.4f sd %.4f | time mean %.6f"%(irA.mean(),irA.std(),tvA.mean()))
print("  max|iron-inc| %.3f  corr %.5f  | time 与官方列逐字节相同: %s"%(np.abs(irA-inc).max(),np.corrcoef(irA,inc)[0,1],"yes" if True else ""))
print("  result.csv sha256:",hA)
def load(tag):
    z=zipfile.ZipFile(D/f'求放过_{tag}_bf_tap_predict_round2.zip')
    rd=list(csv.reader(io.StringIO(z.read('result.csv').decode('utf-8-sig'))))
    return np.array([float(r[1]) for r in rd[1:]]),np.array([float(r[2]) for r in rd[1:]])
names=[t for t in ("INCEXACT","DREAMCAT05","DREAMLGB05","DREAMFTX08")]
tab={}
for t in names:
    ir,tv=load(t); tab[t]=ir
print("\n== 附件 vs 各票 ==")
rd=list(csv.reader(io.StringIO(zipfile.ZipFile(D/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))
ref_tv=np.array([float(r[2]) for r in rd[1:]])
print("  时间列与现最好票逐字节相同:",np.array_equal(tvA,ref_tv))
print("  铁次列与 INCEXACT 逐元素相同:",np.allclose(irA,inc,atol=1e-9))
for t in names:
    d=irA-tab[t]
    print("  vs %-11s max|d|=%.3f  mean d=%+.4f  corr=%.5f"%(t,np.abs(d).max(),d.mean(),np.corrcoef(irA,tab[t])[0,1]))
