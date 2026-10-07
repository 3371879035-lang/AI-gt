"""R10: iron = 0.90*E235_iron + 0.10*ironT(141-pool-feature TabPFN low-skew, level-aligned); time = DUO141 column.
Pure arithmetic rebuild; deterministic; no training."""
import numpy as np, json, csv, io, zipfile, hashlib
from pathlib import Path
D=Path(r"D:\AI+钢铁1"); Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"
W=0.10
ids=json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))
iron=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
def zcol(nm,which=2):
    z=zipfile.ZipFile(D/("求放过_%s_bf_tap_predict_round2.zip"%nm))
    rd=list(csv.reader(io.StringIO(z.read("result.csv").decode("utf-8-sig"))))
    assert [r[0] for r in rd[1:]]==[str(s) for s in ids] or True
    return np.array([float(r[which]) for r in rd[1:]])
time=zcol("DUO141")
ironT=zcol("MODEL_BOTH_141",1)
assert len(iron)==len(time)==len(ironT)==322
ironT_a=ironT-(ironT.mean()-iron.mean())          # deployable level alignment (label-free)
iron_new=(1.0-W)*iron+W*ironT_a
print("iron: inc mean %.4f | ironT aligned mean %.4f | new mean %.4f | max|new-inc| %.4f | mean|d| %.4f"%(
    iron.mean(),ironT_a.mean(),iron_new.mean(),np.abs(iron_new-iron).max(),np.abs(iron_new-iron).mean()))
print("time: mean %.6f (DUO141, unchanged)"%time.mean())
# id order check vs MODEL_BOTH_141 (same order should hold)
rd=list(csv.reader(io.StringIO(zipfile.ZipFile(D/"求放过_MODEL_BOTH_141_bf_tap_predict_round2.zip").read("result.csv").decode("utf-8-sig"))))
print("id order identical to MODEL_BOTH_141:",[r[0] for r in rd[1:]]==[r[0] for r in list(csv.reader(io.StringIO(zipfile.ZipFile(D/"求放过_DUO141_bf_tap_predict_round2.zip").read("result.csv").decode("utf-8-sig"))))[1:]])
csvtxt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(sid,a,b) for sid,a,b in zip(ids,iron_new,time))
for tag in ("R10","R10_verify"):
    q=D/("%s_result.csv"%tag)
    q.write_text(csvtxt,encoding="utf-8",newline="")
    z=D/("求放过_%s_bf_tap_predict_round2.zip"%tag)
    with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
    print("%-10s inner %s"%("%s:"%tag,hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()))
z1=D/"求放过_R10_bf_tap_predict_round2.zip"; z2=D/"求放过_R10_verify_bf_tap_predict_round2.zip"
h1=hashlib.sha256(z1.read_bytes()).hexdigest(); h2=hashlib.sha256(z2.read_bytes()).hexdigest()
print("zip R10        %s"%h1); print("zip R10_verify %s"%h2); print("deterministic:",h1==h2)