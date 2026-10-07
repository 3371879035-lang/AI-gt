import zipfile,csv,io,hashlib,json
from pathlib import Path
import numpy as np
OUT=Path(r'D:\AI+钢铁1'); KIT=Path(r'Z:\REPRO_KIT_POOL141')
ids=[str(x) for x in json.loads((KIT/'inputs'/'sample_ids.json').read_text(encoding='utf-8'))]
inc=np.array([float(x) for x in (KIT/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
ref=list(csv.reader(io.StringIO(zipfile.ZipFile(OUT/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))))
# 1) INCEXACT: 官方96.5146票原样复制(锁分用)
txt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%s,%s\n"%(r[0],r[1],r[2]) for r in ref[1:])
tag="INCEXACT"; q=OUT/f'{tag}_result.csv'; q.write_text(txt,encoding="utf-8",newline="")
z1=OUT/f'求放过_{tag}_bf_tap_predict_round2.zip'; z2=OUT/f'求放过_{tag}_verify_bf_tap_predict_round2.zip'
for z in (z1,z2):
    with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
print("INCEXACT 逐字节等于96.5146票:", hashlib.sha256(zipfile.ZipFile(z1).read('result.csv')).hexdigest()==hashlib.sha256(zipfile.ZipFile(OUT/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv')).hexdigest())
print("  zip sha256:",hashlib.sha256(z1.read_bytes()).hexdigest())
# 2) 官方实测台账
ledger={"E235xmed18130 (incumbent)":"96.5146",
        "E235xmed18135":"96.5146","E235xmed18140":"96.5145","E235xmed18110":"96.5144",
        "FINAL_A(TabPFN,非合规)":"96.4994",
        "DREAMFTX08 (F2 .06 + F8 .02, dev min +3e-5/mean +6e-5)":"96.5086  <-- 今晚实测",
        "DREAMCAT05 (dev -1e-5/0)":"未交","DREAMLGB05 (dev -2e-5/-1e-5)":"未交",
        "DREAMFTT05 (dev +2e-5/+4e-5)":"未交","DREAMFTT08 (dev +1e-5/+4e-5)":"未交"}
json.dump(ledger,open(r'D:\AI+钢铁5\OFFICIAL_LEDGER.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
for k,v in ledger.items(): print("  %-55s %s"%(k,v))
