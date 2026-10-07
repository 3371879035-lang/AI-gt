import hashlib, zipfile, csv, io, os
order=[("1 W75", r"D:\AI+钢铁1\求放过_RETRAINPOOL_W75_bf_tap_predict_round2.zip"),
       ("2 HALF", r"D:\AI+钢铁1\求放过_RETRAINPOOL_HALF_bf_tap_predict_round2.zip"),
       ("3 COMPL", r"D:\AI+钢铁1\求放过_RETRAINPOOL_COMPL_bf_tap_predict_round2.zip"),
       ("4 W25", r"D:\AI+钢铁1\求放过_RETRAINPOOL_W25_bf_tap_predict_round2.zip"),
       ("5 SPOUTv2", r"D:\AI+钢铁1\求放过_RETRAINPOOL_SPOUTv2_bf_tap_predict_round2.zip"),
       ("地板 E235", r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\求放过_bf_tap_predict_round2.zip")]
for name,p in order:
    if not os.path.exists(p): print(name,"MISSING:",p); continue
    z=zipfile.ZipFile(p); inner=z.read("result.csv")
    r=list(csv.reader(io.StringIO(inner.decode("utf-8-sig"))))
    print("%-11s %s\n            rows=%d  inner=%s\n            zip  %s\n            csv  %s\n"%(
        name,p,len(r)-1,z.namelist(),
        hashlib.sha256(open(p,'rb').read()).hexdigest(),hashlib.sha256(inner).hexdigest()))