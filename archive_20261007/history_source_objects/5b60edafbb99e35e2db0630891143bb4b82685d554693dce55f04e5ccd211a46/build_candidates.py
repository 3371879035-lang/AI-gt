import zipfile, io, hashlib, json, shutil
from pathlib import Path
import pandas as pd, numpy as np
G = Path(r'D:\AI+钢铁\work\repro\gh')
W = Path(r'D:\AI+钢铁\repro_repo\work')
out = {}
for nm, tag in (('full-iron-three.zip','R19_IronOOF3'), ('full-iron-five.zip','R20_IronOOF5')):
    z = zipfile.ZipFile(G/nm)
    inner = [n for n in z.namelist() if n.endswith('.zip')]
    data = z.read(inner[0])
    open(G/(tag+'_submission.zip'),'wb').write(data)
    zz = zipfile.ZipFile(io.BytesIO(data))
    df = pd.read_csv(io.BytesIO(zz.read('result.csv')))
    out[tag] = df
    print('%-16s entries=%s rows=%d csv_sha=%s' % (tag, zz.namelist(), len(df), hashlib.sha256(zz.read('result.csv')).hexdigest()[:16]))
prod = pd.read_csv(W/'structural_dream_20260927_r03_submission'/'submission'/'result.csv')
tmpl = pd.read_csv(r'D:\AI+钢铁\复赛_test\result_template(1).csv')
base_ids = prod.sample_id.tolist()
for k, df in out.items():
    assert df.sample_id.tolist()==base_ids==tmpl.sample_id.tolist(), k
    print('%-16s ids OK' % k)
A, B = out['R20_IronOOF5'], out['R19_IronOOF3']
print('time  A==ProdAug:', np.array_equal(A.pred_tap_time_len.values, prod.pred_tap_time_len.values),
      ' B==ProdAug:', np.array_equal(B.pred_tap_time_len.values, prod.pred_tap_time_len.values))
dAB = A.pred_tap_iron.values - B.pred_tap_iron.values
dA  = A.pred_tap_iron.values - prod.pred_tap_iron.values
dAP = A.pred_tap_iron.values - pd.read_csv(r'D:\AI+钢铁\releases\submission_candidates_20260928\_R20_OOF5_Iron_build\result.csv').pred_tap_iron.values
print('A-B iron: mean|d|=%.4f max=%.4f  corr(A,ProdAug iron)=%.4f' % (np.abs(dAB).mean(), np.abs(dAB).max(), np.corrcoef(dA, prod.pred_tap_iron.values)[0,1]))
print('A vs my local V22 iron: mean|d|=%.4f max=%.4f' % (np.abs(dAP).mean(), np.abs(dAP).max()))
print('A iron: mean %.4f sd %.4f | B iron: mean %.4f' % (A.pred_tap_iron.mean(), A.pred_tap_iron.std(), B.pred_tap_iron.mean()))
json.dump({'A_vs_B_iron_meanabs':float(np.abs(dAB).mean()), 'A_vs_V22_iron_meanabs':float(np.abs(dAP).mean())}, open(r'D:\AI+钢铁\work\repro\gh\candidate_diff.json','w'), indent=1)
