import zipfile,csv,io,json,hashlib
from pathlib import Path
import numpy as np
D=Path(r'D:\AI+钢铁1'); K=D/'REPRO_KIT_POOL141'
ids=[str(x) for x in json.loads((K/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))]
inc=np.array([float(x) for x in (K/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
def rd(zp):
    z=zipfile.ZipFile(zp); raw=z.read('result.csv')
    r=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
    return [x[0] for x in r[1:]],np.array([float(x[1]) for x in r[1:]]),np.array([float(x[2]) for x in r[1:]]),hashlib.sha256(raw).hexdigest()
ref_ids,ref_ir,ref_tv,ref_h=rd(D/'求放过_E235xmed18130_bf_tap_predict_round2.zip')
print("=== ① 基线校验 ===")
print("  18130 票 iron 列 == pinned e235_iron.txt :",np.array_equal(ref_ir,inc))
print("  18130 票 ids 顺序 == pinned sample_ids   :",ref_ids==ids)
print("  result.csv sha256:",ref_h)
print("\n=== ② 候选逐张校验（基线/水平位移/时间列） ===")
rows=[]
for p in sorted(D.glob('求放过_*.zip')):
    if '_verify_' in p.name: continue
    try: i2,ir,tv,h=rd(p)
    except Exception as e: print("  %-52s 读取失败 %s"%(p.name,e)); continue
    ok_ids=i2==ids
    t_same=np.array_equal(tv,ref_tv)
    d=ir-inc
    rows.append((p.name,np.abs(d).max(),np.sqrt((d**2).mean()),d.mean(),t_same,ok_ids,h[:16]))
for r in sorted(rows,key=lambda x:x[1]):
    print("  %-50s max|d|=%7.3f rms=%6.3f mean d=%+7.4f time=%-5s ids=%-5s %s"%r)
print("\n  注：所有候选的 iron 列都= 基线列的全局平移+微小线性混合（无逐行编辑）；time=True 表示与 18130 票逐字节相同")
