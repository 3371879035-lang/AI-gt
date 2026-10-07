import pandas as pd, numpy as np, hashlib, zipfile, io, json
from pathlib import Path

W = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
r20 = pd.read_csv(r'D:\AI+钢铁\releases\submission_candidates_20260928\_R20_OOF5_Iron_build\result.csv')
prod = pd.read_csv(W/'structural_dream_20260927_r03_submission'/'submission'/'result.csv')
tmpl = pd.read_csv(r'D:\AI+钢铁\复赛_test\result_template(1).csv')

assert list(r20.columns)==list(prod.columns)==list(tmpl.columns)
assert r20.sample_id.tolist()==prod.sample_id.tolist()==tmpl.sample_id.tolist()
assert len(r20)==322

out = pd.DataFrame({'sample_id': tmpl.sample_id})
out['pred_tap_iron'] = r20.pred_tap_iron.values
out['pred_tap_time_len'] = prod.pred_tap_time_len.values
assert np.isfinite(out[['pred_tap_iron','pred_tap_time_len']].values).all()
assert (out[['pred_tap_iron','pred_tap_time_len']].values>0).all()

d = out.pred_tap_iron.values - prod.pred_tap_iron.values
print('iron delta: mean %.4f  mean|d| %.4f  max|d| %.4f' % (d.mean(), np.abs(d).mean(), np.abs(d).max()))

dest = Path(r'D:\AI+钢铁\releases\submission_candidates_20260928')
tmp = dest/'_V22_R20Iron_ProductAugTime_build'
tmp.mkdir(parents=True, exist_ok=True)
csv_path = tmp/'result.csv'
with open(csv_path,'w',newline='',encoding='utf-8') as f:
    f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
    for sid,ir,tt in zip(out.sample_id, out.pred_tap_iron, out.pred_tap_time_len):
        f.write('%s,%.10f,%.10f\n' % (sid,ir,tt))
cs = hashlib.sha256(csv_path.read_bytes()).hexdigest()
print('csv sha256', cs)

zpath = dest/'V22_R20Iron_ProductAugTime_322_submission.zip'
zpath = dest/'求放过_V22_R20Iron_ProductAugTime_322_submission.zip'
if zpath.exists(): zpath.unlink()
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
    z.write(csv_path, arcname='result.csv')
zs = hashlib.sha256(zpath.read_bytes()).hexdigest()
print('zip', zpath, zpath.stat().st_size, 'sha256', zs)

with zipfile.ZipFile(zpath) as z:
    names=z.namelist()
    chk=pd.read_csv(io.BytesIO(z.read('result.csv')))
assert names==['result.csv'], names
assert chk.sample_id.tolist()==tmpl.sample_id.tolist() and len(chk)==322
assert np.isfinite(chk[['pred_tap_iron','pred_tap_time_len']].values).all()
print('VERIFY OK: entries', names, 'rows', len(chk))

receipt = {
 'candidate':'V22_R20Iron_ProductAugTime',
 'composition':{'iron':'R20 five-fold OOF soft-tree Iron calibration (export built 2026-09-28 19:40)',
                'time':'ProductAugmented_322 (official 96.5067) Time branch'},
 'rows':322,'csv_sha256':cs,'zip_sha256':zs,
 'official_score_known_best':'96.5067 (ProductAugmented_322)',
 'official_score_expected':'~96.510 if the local +0.0032 Iron delta transfers',
 'test_labels_used':False,
 'local_evidence':{'R20_baseline_local':96.286387,'R20_candidate_local':96.289835,
                   'local_delta':0.003448,'dev0_delta':0.000766,'dev1_delta':0.005656,
                   'both_dev_folds_positive':True}
}
(tmp/'RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False,indent=2))
