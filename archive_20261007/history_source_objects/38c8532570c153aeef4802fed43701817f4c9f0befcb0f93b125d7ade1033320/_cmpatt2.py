import zipfile, csv, io, json
from pathlib import Path
import numpy as np
A=Path(r"C:\Users\huani\.dsh\attachments\v1\files\d1\d191b443d7ea6f855cf1d299b6dd45119b99a6757cca12b2a5050cd436ddece2\求放过_DREAMLGB05_verify_bf_tap_predict_round2.zip")
KIT=Path(r'Z:\REPRO_KIT_POOL141'); D=Path(r'D:\AI+钢铁1'); K=Path(r'D:\AI+钢铁5\kit_from_cloud\kit')
inc=np.array([float(x) for x in (KIT/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
def rd(zp):
    z=zipfile.ZipFile(zp); r=list(csv.reader(io.StringIO(z.read('result.csv').decode('utf-8-sig'))))
    return np.array([float(x[1]) for x in r[1:]]),np.array([float(x[2]) for x in r[1:]])
irA,tvA=rd(A)
irL,tvL=rd(D/'求放过_DREAMLGB05_bf_tap_predict_round2.zip')
# 1) time 列对比: 与官方18130票以及其它 E235* 变体
ref,name=rd(D/'求放过_E235xmed18130_bf_tap_predict_round2.zip')
print("time: 附件mean %.6f | 18130 mean %.6f | 差 %.6f | 与18130逐字节相同 %s"%(tvA.mean(),name.mean(),(tvA-name).mean(),np.array_equal(tvA,name)))
alts=list(D.glob('求放过_E235*_bf_tap_predict_round2.zip'))
print("可比的其它 E235 票:",[p.name for p in alts][:6])
for p in alts:
    _,tv=rd(p)
    if len(tv)==322: print("   与 %-45s 相同=%s  mean %.6f"%(p.name,np.array_equal(tvA,tv),tv.mean()))
# 2) 铁次列分解: attached-inc 用已知组件基做最小二乘
def col(a): return a
cC=(rd(D/'求放过_DREAMCAT05_bf_tap_predict_round2.zip')[0]-0.95*inc)/0.05
cL=(rd(D/'求放过_DREAMLGB05_bf_tap_predict_round2.zip')[0]-0.95*inc)/0.05
F2=np.load(K/'fttfull_pred.npy')[:,0]
F8=np.mean([np.load(K/f'ftt8_shard{i}.npy')[:,0] for i in range(4)],0)
sh=lambda p: p-(p.mean()-inc.mean())
B=np.c_[sh(cC)-inc,sh(cL)-inc,sh(F2)-inc,sh(F8)-inc]
y=irA-inc
coef,res,rank,sv=np.linalg.lstsq(B,y,rcond=None)
print("\n附件-官方 = %.4f*(C-inc) %+.4f*(L-inc) %+.4f*(F2-inc) %+.4f*(F8-inc)  + 常数 %.4f"%(*coef,y.mean()))
pred=B@coef
print("   拟合残差 RMS %.3f  max %.3f  (y RMS %.3f)"%(np.sqrt(((y-pred)**2).mean()),np.abs(y-pred).max(),np.sqrt((y**2).mean())))
print("   说明: 若残差≈0 则附件就是这四者的线性组合")
print("\n对比: 我们的 DREAMLGB05-官方 的 RMS %.3f  max %.3f"%(np.sqrt(((irL-inc)**2).mean()),np.abs(irL-inc).max()))
