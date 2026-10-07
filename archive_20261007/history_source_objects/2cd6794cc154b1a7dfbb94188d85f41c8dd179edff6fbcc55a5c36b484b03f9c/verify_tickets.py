"""独立核验：对每个候选 ZIP 做结构与一致性检查，并对混合票做"从分量重算"的复核。
用法： D:\python\python.exe -X utf8 -B Z:\driver\verify_tickets.py
"""
import sys, os, csv, io, zipfile, hashlib
import numpy as np
REF=r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\求放过_bf_tap_predict_round2.zip"
POOL=r"D:\AI+钢铁1\RETRAINPOOL_result.csv"
TABPFN={ "TABPFN_BLEND": (r"Z:\research\tabpfn\tabpfn_full.npy", 0.90),
         "TABPFN_LOWSKEW": (r"Z:\research\tabpfn\tabpfn_lowskew_full.npy", 0.80) }
CANDS=[("TABPFN_DUO_TRIMPOOL", r"D:\AI+钢铁1\求放过_TABPFN_DUO_TRIMPOOL_bf_tap_predict_round2.zip", None),
       ("TABPFN_TRIMPOOL_W12", r"D:\AI+钢铁1\求放过_TABPFN_TRIMPOOL_W12_bf_tap_predict_round2.zip", None),
       ("TRIMPOOL", r"D:\AI+钢铁1\求放过_TRIMPOOL_bf_tap_predict_round2.zip", None),
       ("W75_TABPFN", r"D:\AI+钢铁1\求放过_W75_TABPFN_bf_tap_predict_round2.zip", None),
       ("TABPFN_ONLY", r"D:\AI+钢铁1\求放过_TABPFN_ONLY_bf_tap_predict_round2.zip", None),
       ("TABPFN_LOWSKEW_ONLY", r"D:\AI+钢铁1\求放过_TABPFN_LOWSKEW_ONLY_bf_tap_predict_round2.zip", None),
       ("TABICL_ONLY", r"D:\AI+钢铁1\求放过_TABICL_ONLY_bf_tap_predict_round2.zip", None),
       ("TABDPT_ONLY", r"D:\AI+钢铁1\求放过_TABDPT_ONLY_bf_tap_predict_round2.zip", None),
       ("TABPFN_BLEND_W12", r"D:\AI+钢铁1\求放过_TABPFN_BLEND_W12_bf_tap_predict_round2.zip", (r"Z:\research\tabpfn\tabpfn_full.npy", 0.88)),
       ("W75", r"D:\AI+钢铁1\求放过_RETRAINPOOL_W75_bf_tap_predict_round2.zip", None),
       ("HALF", r"D:\AI+钢铁1\求放过_RETRAINPOOL_HALF_bf_tap_predict_round2.zip", None),
       ("W25", r"D:\AI+钢铁1\求放过_RETRAINPOOL_W25_bf_tap_predict_round2.zip", None),
       ("POOL", r"D:\AI+钢铁1\求放过_RETRAINPOOL_bf_tap_predict_round2.zip", None),
       ("SPOUTv2", r"D:\AI+钢铁1\求放过_RETRAINPOOL_SPOUTv2_bf_tap_predict_round2.zip", None),
       ("COMPL", r"D:\AI+钢铁1\求放过_RETRAINPOOL_COMPL_bf_tap_predict_round2.zip", None),
       ("TABPFN_BLEND", r"D:\AI+钢铁1\求放过_TABPFN_BLEND_bf_tap_predict_round2.zip", TABPFN["TABPFN_BLEND"]),
       ("TABPFN_LOWSKEW", r"D:\AI+钢铁1\求放过_TABPFN_LOWSKEW_bf_tap_predict_round2.zip", TABPFN["TABPFN_LOWSKEW"])]
def read_zip(p):
    with zipfile.ZipFile(p) as z:
        names=z.namelist(); inner=z.read(names[0]) if names else b""
    rows=list(csv.reader(io.StringIO(inner.decode("utf-8-sig"))))
    hdr=rows[0]; data=rows[1:]
    ids=[r[0] for r in data]; iron=[r[1] for r in data]; tm=np.array([float(r[2]) for r in data])
    return names,hdr,ids,iron,tm,inner
_,h0,ref_ids,ref_iron,ref_tm,_ = read_zip(REF)
pool=np.array([float(r[2]) for r in list(csv.reader(open(POOL,encoding="utf-8")))[1:]])
print("参考 E235: %d 行, mean(time)=%.6f\n"%(len(ref_ids), ref_tm.mean()))
print("%-16s %6s %8s %10s %10s %10s %10s  %s"%("票","行数","ID顺序","铁列一致","均值对齐","时间范围","重算复核","zip sha256[0:16]"))
ok_all=True
for name,p,blend in CANDS:
    if not os.path.exists(p): print("%-16s MISSING %s"%(name,p)); ok_all=False; continue
    names,hdr,ids,iron,tm,inner=read_zip(p)
    n=len(ids); idok=(ids==ref_ids); irok=(iron==ref_iron)
    meanok=abs(tm.mean()-ref_tm.mean())<1e-6
    rngok=(tm.min()>30 and tm.max()<400 and np.isfinite(tm).all())
    recon="n/a"
    if blend is not None:
        w,arr=blend[1],np.load(blend[0])
        dep=w*pool+(1-w)*arr; dep=dep-(dep.mean()-ref_tm.mean())
        d=float(np.abs(dep-tm).max()); recon=("PASS %.2e"%d) if d<1e-9 else ("FAIL %.2e"%d)
        if d>=1e-9: ok_all=False
    single=(names==["result.csv"])
    hz=hashlib.sha256(open(p,'rb').read()).hexdigest()
    ok = (n==322 and idok and irok and meanok and rngok and single and recon in ("n/a",) or (recon.startswith("PASS")))
    good = (n==322 and idok and irok and meanok and rngok and single and (recon=="n/a" or recon.startswith("PASS")))
    ok_all &= good
    print("%-16s %6d %8s %10s %10s %5.0f-%-5.0f %10s  %s  %s"%(name,n,"OK" if idok else "FAIL","OK" if irok else "FAIL",
          "OK" if meanok else "FAIL",tm.min(),tm.max(),recon,hz[:16],"" if good else "<== 检查失败"))
print("\n总判定: %s"%("全部通过" if ok_all else "有失败项"))