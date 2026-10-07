import hashlib, zipfile
from pathlib import Path
A=Path(r"C:\Users\huani\.dsh\attachments\v1\files\a0\a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c\1ed7877d-af95-482c-91c3-77feee33f607_求放过-E235xmed18130-bf-tap-predict-round2 (1).zip")
L=Path(r"D:\AI+钢铁1\求放过_E235xmed18130_bf_tap_predict_round2.zip")
M=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580_结果文件_submission.zip")
R=Path(r"D:\AI+钢铁5\复赛提交文档\reproduced\result.csv")
def zs(p):
    z=zipfile.ZipFile(p); names=z.namelist()
    return hashlib.sha256(p.read_bytes()).hexdigest(), names, hashlib.sha256(z.read("result.csv")).hexdigest(), z.read("result.csv")
for nm,p in (("用户附件(榜面)",A),("本地票",L),("材料内提交zip",M)):
    h,n,ih,_=zs(p); print("%-14s zip=%s  names=%s  inner=%s"%(nm,h[:32],n,ih[:32]))
ha,_,iha,ba=zs(A); hl,_,ihl,bl=zs(L); hm,_,ihm,bm=zs(M)
rep=R.read_bytes()
print()
print("附件 == 本地票       :",ha==hl and ba==bl)
print("附件 == 材料内提交zip :",ha==hm and ba==bm)
print("附件内层 == 复现输出  :",iha==hashlib.sha256(rep).hexdigest() and ba==rep)
print("附件内层 csv sha256   :",iha)
print("复现输出 csv sha256   :",hashlib.sha256(rep).hexdigest())
