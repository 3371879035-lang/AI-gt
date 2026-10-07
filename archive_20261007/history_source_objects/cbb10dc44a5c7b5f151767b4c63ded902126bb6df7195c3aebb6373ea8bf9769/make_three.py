import zipfile, io, hashlib, json
from pathlib import Path
import pandas as pd, numpy as np
G = Path(r'D:\AI+钢铁\work\repro\gh'); DST = Path(r'D:\AI+钢铁')
W = Path(r'D:\AI+钢铁\repro_repo\work')
tmpl = pd.read_csv(r'D:\AI+钢铁\复赛_test\result_template(1).csv')
prod = pd.read_csv(W/'structural_dream_20260927_r03_submission'/'submission'/'result.csv')
v22  = pd.read_csv(r'D:\AI+钢铁\releases\submission_candidates_20260928\_R20_OOF5_Iron_build\result.csv')
def read(zp):
    z=zipfile.ZipFile(G/zp); inner=[n for n in z.namelist() if n.endswith('.zip')][0]
    zz=zipfile.ZipFile(io.BytesIO(z.read(inner)))
    return pd.read_csv(io.BytesIO(zz.read('result.csv')))
A = read('full-iron-five.zip')   # R20 OOF5
B = read('full-iron-three.zip')  # R19 OOF3
consensus = (A.pred_tap_iron.values + B.pred_tap_iron.values + v22.pred_tap_iron.values)/3.0
cands = {
 'C1_R20IronOOF5_ProductTime': (A.pred_tap_iron.values, 'r20_oof5'),
 'C2_R19IronOOF3_ProductTime': (B.pred_tap_iron.values, 'r19_oof3'),
 'C3_consensus3_ProductTime' : (consensus, 'mean(r19_oof3, r20_oof5, local_oof5)'),
}
rows=[]
for name,(iron,src) in cands.items():
    df = pd.DataFrame({'sample_id': tmpl.sample_id.values, 'pred_tap_iron': iron,
                       'pred_tap_time_len': prod.pred_tap_time_len.values})
    assert len(df)==322 and np.isfinite(df.iloc[:,1:].values).all() and (df.iloc[:,1:].values>0).all()
    assert df.sample_id.tolist()==tmpl.sample_id.tolist()
    p = DST/f'求放过_{name}_322_submission.zip'
    tmp = DST/'work'/f'_tmp_{name}.csv'
    with open(tmp,'w',newline='',encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for sid,ir,tt in zip(df.sample_id,df.pred_tap_iron,df.pred_tap_time_len):
            f.write('%s,%.10f,%.10f\n'%(sid,ir,tt))
    if p.exists(): p.unlink()
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z: z.write(tmp, arcname='result.csv')
    chk_csv=hashlib.sha256(tmp.read_bytes()).hexdigest(); chk_zip=hashlib.sha256(p.read_bytes()).hexdigest()
    zz=zipfile.ZipFile(p); names=zz.namelist(); d2=pd.read_csv(io.BytesIO(zz.read('result.csv')))
    assert names==['result.csv'] and d2.sample_id.tolist()==tmpl.sample_id.tolist() and len(d2)==322
    d=iron-prod.pred_tap_iron.values
    rows.append(dict(candidate=name, iron_source=src, zip=str(p), size=p.stat().st_size,
                     zip_sha256=chk_zip, csv_sha256=chk_csv,
                     iron_delta_vs_champion_meanabs=float(np.abs(d).mean()),
                     iron_delta_vs_champion_max=float(np.abs(d).max()),
                     iron_delta_mean=float(d.mean())))
    print('%-32s size=%5d  mean|di|=%.4f max|di|=%.4f  zip=%s' % (name, p.stat().st_size, np.abs(d).mean(), np.abs(d).max(), chk_zip[:16]))
json.dump(rows, open(DST/'work'/'repro'/'THREE_CANDIDATES_20260928.json','w'), ensure_ascii=False, indent=1)
