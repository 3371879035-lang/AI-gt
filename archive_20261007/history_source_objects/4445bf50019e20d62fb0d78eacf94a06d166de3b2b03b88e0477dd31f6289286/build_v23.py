import pandas as pd, numpy as np, hashlib, zipfile, io, json
from pathlib import Path
W = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
v21 = pd.read_csv(r'D:\AI+钢铁\work\v21_air_delta_result.csv')
prod = pd.read_csv(W/'structural_dream_20260927_r03_submission'/'submission'/'result.csv')
tmpl = pd.read_csv(r'D:\AI+钢铁\复赛_test\result_template(1).csv')
assert list(v21.columns)==list(prod.columns)==list(tmpl.columns)
assert v21.sample_id.tolist()==prod.sample_id.tolist()==tmpl.sample_id.tolist() and len(v21)==322
out = pd.DataFrame({'sample_id': tmpl.sample_id})
out['pred_tap_iron'] = v21.pred_tap_iron.values
out['pred_tap_time_len'] = prod.pred_tap_time_len.values
assert np.isfinite(out[['pred_tap_iron','pred_tap_time_len']].values).all()
d = out.pred_tap_iron.values - prod.pred_tap_iron.values
print('iron delta: mean %.4f  mean|d| %.4f  max|d| %.4f' % (d.mean(), np.abs(d).mean(), np.abs(d).max()))
dest = Path(r'D:\AI+钢铁\releases\submission_candidates_20260928')
tmp = dest/'_V23_AirDeltaIron_ProductAugTime_build'; tmp.mkdir(parents=True, exist_ok=True)
csv_path = tmp/'result.csv'
with open(csv_path,'w',newline='',encoding='utf-8') as f:
    f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
    for sid,ir,tt in zip(out.sample_id, out.pred_tap_iron, out.pred_tap_time_len):
        f.write('%s,%.10f,%.10f\n' % (sid,ir,tt))
cs = hashlib.sha256(csv_path.read_bytes()).hexdigest()
zpath = dest/'求放过_V23_AirDeltaIron_ProductAugTime_322_submission.zip'
if zpath.exists(): zpath.unlink()
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z: z.write(csv_path, arcname='result.csv')
zs = hashlib.sha256(zpath.read_bytes()).hexdigest()
with zipfile.ZipFile(zpath) as z:
    names=z.namelist(); chk=pd.read_csv(io.BytesIO(z.read('result.csv')))
assert names==['result.csv'] and chk.sample_id.tolist()==tmpl.sample_id.tolist() and len(chk)==322
print('zip', zpath, zpath.stat().st_size, 'sha256', zs)
print('csv sha256', cs)
