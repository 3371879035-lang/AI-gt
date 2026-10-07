import hashlib, zipfile, csv, io, os
items=[("W75 (推荐)", r"D:\AI+钢铁1\求放过_RETRAINPOOL_W75_bf_tap_predict_round2.zip"),
       ("SPOUTv2 (备选)", r"D:\AI+钢铁1\求放过_RETRAINPOOL_SPOUTv2_bf_tap_predict_round2.zip"),
       ("E235 (地板)", r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\求放过_bf_tap_predict_round2.zip")]
for name,p in items:
    if not os.path.exists(p): print(name,"MISSING",p); continue
    z=zipfile.ZipFile(p); inner=z.read("result.csv")
    r=list(csv.reader(io.StringIO(inner.decode("utf-8-sig"))))
    print("%s\n  文件: %s\n  大小: %d bytes | 行数: %d | 内层: %s\n  zip sha256: %s\n  csv sha256: %s"%(
        name,p,os.path.getsize(p),len(r)-1,z.namelist(),
        hashlib.sha256(open(p,'rb').read()).hexdigest(),hashlib.sha256(inner).hexdigest()))