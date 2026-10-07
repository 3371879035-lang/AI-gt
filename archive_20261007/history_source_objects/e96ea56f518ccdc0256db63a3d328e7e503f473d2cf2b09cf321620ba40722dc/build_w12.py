import sys, os, csv, io, zipfile, hashlib
import numpy as np
from pathlib import Path
Z=Path("Z:/")
pool=np.array([float(r[2]) for r in list(csv.reader(open(r"D:\AI+钢铁1\RETRAINPOOL_result.csv",encoding="utf-8")))[1:]])
tp=np.load(str(Z/"research"/"tabpfn"/"tabpfn_full.npy"))
with open(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv",encoding="utf-8-sig",newline="") as fh: er=list(csv.reader(fh))
ids=[r[0] for r in er[1:]]; iron=[r[1] for r in er[1:]]; e235=np.array([float(r[2]) for r in er[1:]])
for w,tag in ((0.88,"TABPFN_BLEND_W12"),):
    dep=w*pool+(1-w)*tp; dep=dep-(dep.mean()-e235.mean())
    q=r"D:\AI+钢铁1\%s_result.csv"%tag; z=r"D:\AI+钢铁1\求放过_%s_bf_tap_predict_round2.zip"%tag
    with open(q,"w",newline="",encoding="utf-8") as fh:
        fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
        for sid,ir,tv in zip(ids,iron,dep): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
    with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
    print("%s (%.0f%% pool + %.0f%% tabpfn) rms_vs_pool %.4f rms_vs_E235 %.4f\n  zip %s\n  csv %s"%(
        tag,w*100,(1-w)*100,float(np.sqrt(((dep-pool)**2).mean())),float(np.sqrt(((dep-e235)**2).mean())),
        hashlib.sha256(open(z,'rb').read()).hexdigest(),hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()))