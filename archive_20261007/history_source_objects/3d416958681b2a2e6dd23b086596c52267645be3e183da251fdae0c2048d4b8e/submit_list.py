import hashlib, zipfile, glob, os, csv, io, json
rows=[]
files=sorted(glob.glob(r"D:\AI+钢铁1\求放过_RETRAINPOOL*.zip"))
# order: SPOUT, W75, HALF, W25, POOL
order={"SPOUT":0,"W75":1,"HALF":2,"W25":3,"RETRAINPOOL_":4}
def key(p):
    n=os.path.basename(p)
    if "SPOUT" in n: return 0
    if "W75" in n: return 1
    if "HALF" in n: return 2
    if "W25" in n: return 3
    return 4
files=sorted(files,key=key)
E235=r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\求放过_bf_tap_predict_round2.zip"
out=["# 提交清单 2026-10-03（探针；平台取最高分，无下行风险）","","| # | 文件 | zip sha256 | result.csv sha256 | rows |",
     "|---|---|---|---|---|"]
for i,p in enumerate([E235]+files):
    z=zipfile.ZipFile(p); inner=z.read("result.csv")
    r=list(csv.reader(io.StringIO(inner.decode("utf-8-sig"))))
    hz=hashlib.sha256(open(p,'rb').read()).hexdigest(); hi=hashlib.sha256(inner).hexdigest()
    tag=("E235 96.5136 当前最好（兜底）" if i==0 else os.path.basename(p).replace("求放过_","").replace("_bf_tap_predict_round2.zip",""))
    out.append("| %d | `%s`<br>%s | `%s` | `%s` | %d |" % (i, os.path.basename(p), tag, hz, hi, len(r)-1))
open(r"Z:\SUBMIT_LIST_20261003.md","w",encoding="utf-8").write("\n".join(out))
print("\n".join(out))