import zipfile, io, hashlib
from pathlib import Path
import pandas as pd, numpy as np
W = Path(r'D:\AI+钢铁\repro_repo\work')
DQ = Path(r'D:\AI+钢铁')
prod = pd.read_csv(W/'structural_dream_20260927_r03_submission'/'submission'/'result.csv')
v20y = pd.read_csv(r'D:\AI+钢铁\work\gpt_repo\work\v20y_final_20260926\submission\submission.zip'.replace('submission.zip','submission/submission.zip')) if False else None
z = zipfile.ZipFile(r'D:\AI+钢铁\work\gpt_repo\work\v20y_final_20260926\submission\submission.zip')
v20y = pd.read_csv(io.BytesIO(z.read('result.csv')))
files = {'R20_as_submitted (user-attached)': Path(r'D:\AI+钢铁\work\..\..\AI+钢铁').exists() }
r20 = pd.read_csv(r'D:\AI+钢铁\releases\submission_candidates_20260928\_R20_OOF5_Iron_build\result.csv')
print('R20 zip sha256:', hashlib.sha256(Path(r'D:\AI+钢铁\releases\submission_candidates_20260928\求放过_R20_OOF5_Iron_322_submission.zip').read_bytes()).hexdigest())
print('   user-reported sha256: b80db60528851c06a3b9ef01320a884b29da593ce810af1cbba824271c20ca06')
print()
def bounds(name, df, iron_ref, time_ref, iron_wmape_ref, time_wmape_ref, score_ref, note):
    di = np.abs(df.pred_tap_iron.values - iron_ref); dt = np.abs(df.pred_tap_time_len.values - time_ref)
    # worst case: all deltas add to the error
    d_iron_worst = (di.sum())/np.abs(iron_ref).sum()
    d_time_worst = (dt.sum())/np.abs(time_ref).sum()
    lo = score_ref - 50*(d_iron_worst + d_time_worst)
    hi = score_ref + 50*(d_iron_worst + d_time_worst)
    print('%-34s vs %s: mean|diron|=%.4f t, mean|dtime|=%.4f t' % (name, note, di.mean(), dt.mean()))
    print('     worst-case score window: [%.4f, %.4f]  (time identical: %s)' % (lo, hi, bool(np.array_equal(df.pred_tap_time_len.values, time_ref))))
    return lo, hi
print('=== if compared against V20Y (score 96.4786) ===')
bounds('R20 file', r20, v20y.pred_tap_iron.values, v20y.pred_tap_time_len.values, 0.035057, 0.035371, 96.4786, 'V20Y')
print()
print('=== if compared against champion ProductAugmented (score 96.5067) ===')
C1 = pd.read_csv(io.BytesIO(zipfile.ZipFile(DQ/'求放过_C1_R20IronOOF5_ProductTime_322_submission.zip').read('result.csv')))
C2 = pd.read_csv(io.BytesIO(zipfile.ZipFile(DQ/'求放过_C2_R19IronOOF3_ProductTime_322_submission.zip').read('result.csv')))
C3 = pd.read_csv(io.BytesIO(zipfile.ZipFile(DQ/'求放过_C3_consensus3_ProductTime_322_submission.zip').read('result.csv')))
for nm, df in (('C1',C1),('C2',C2),('C3',C3),('R20 file',r20)):
    bounds(nm, df, prod.pred_tap_iron.values, prod.pred_tap_time_len.values, 0.035057, 0.034810, 96.5067, 'ProductAugmented')
