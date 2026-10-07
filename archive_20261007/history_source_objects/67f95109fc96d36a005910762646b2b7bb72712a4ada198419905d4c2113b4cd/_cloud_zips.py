import hashlib, zipfile, glob, os, io, csv
targets=[("优先_C063_官方96.5134.zip",None),("历史_01_Codex2_PairedMean_Product_PC.zip",None),
         ("历史_03_DeepSeek_ld_combo6.zip",None),("历史_04_Codex1_C062_Attention.zip",None),
         ("历史_05_DeepSeek_ld_w74a48k29.zip",None),("探索_FULLV16_未证明提升.zip",None),
         ("历史_GP_candidate01_gp_primary.zip",None),("历史_GP_candidate02_gp_compact50.zip",None),
         ("历史_GP_candidate03_guarded_compact.zip",None)]
base=r"C:\Users\huani\Desktop\AI+钢铁云\01_可直接提交"
known={ "a938b5f777d4ca0935a4296cb15d64257ba3a07fb93a5a59a25dfdfdd53f9f0c":"C063_Bilinear csv (D2)",
        "c67cd26488add6edf8164b0762b854f139103ed37d5ae7f4721ab5cf941b8ddb":"RETRAINPOOL_HALF csv"}
for nm,_ in targets:
    p=os.path.join(base,nm)
    if not os.path.exists(p): print(nm,"MISSING"); continue
    z=zipfile.ZipFile(p); names=z.namelist()
    inner=z.read(names[0]) if names else b""
    hz=hashlib.sha256(open(p,'rb').read()).hexdigest(); hi=hashlib.sha256(inner).hexdigest()
    r=list(csv.reader(io.StringIO(inner.decode("utf-8-sig"))))
    ir=[x[1] for x in r[1:3]]; tm=[x[2] for x in r[1:3]]
    print("%-46s inner=%s/%d rows\n    zip %s\n    csv %s %s" % (nm, names, len(r)-1, hz[:24], hi[:24], known.get(hi,"")))