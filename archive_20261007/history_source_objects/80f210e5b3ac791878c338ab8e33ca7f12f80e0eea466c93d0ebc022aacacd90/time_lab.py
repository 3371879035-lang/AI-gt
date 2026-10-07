"""Train NEW ProductAugmented time experts (today) and build seed-averaged candidates.
Champion Time = 0.5*MDV2_baseline + 0.5*mean(expert_time).  Iron is copied from the champion.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import json, sys, hashlib, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, zipfile
from concurrent.futures import ThreadPoolExecutor

REPO = Path(r'D:\AI+钢铁\repro_repo')
ST   = REPO/'_stage'/'r03_time_export'
SRC  = REPO/'work'/'structural_dream_20260927_r03_submission'
OUT  = Path(r'D:\AI+钢铁\work\repro\time_out'); OUT.mkdir(parents=True, exist_ok=True)
ST.mkdir(parents=True, exist_ok=True)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m; spec.loader.exec_module(m); return m

helpers = load('prior_export_helpers', REPO/'work'/'overnight_dream_20260927'/'delivery'/'export_finalists.py')
model   = load('candidate_model', REPO/'work'/'structural_dream_20260927_r03_confirm'/'distribution.py')
man     = json.loads((SRC/'MANIFEST.json').read_text(encoding='utf-8'))
recipe  = man['recipe']
x, y, xe, ids, names = helpers.load_data()
print('data', x.shape, y.shape, xe.shape, flush=True)

NEW = [260931, 260932, 260933, 260934]
ALL = [260927, 260928] + NEW

def fit(seed):
    f = OUT/f'pred_{seed}.npz'
    if f.exists():
        with np.load(f) as z: return seed, z['pred'].copy(), int(z['selected_epochs'])
    pred, meta = model.fit_predict(recipe, x, y, xe, seed=seed, feature_names=names)
    helpers.validate_prediction(ids, pred)
    np.savez_compressed(f, pred=pred, selected_epochs=np.array(meta['selected_epochs']))
    print('fitted seed', seed, 'epochs', meta['selected_epochs'], flush=True)
    return seed, pred, int(meta['selected_epochs'])

with ThreadPoolExecutor(max_workers=4) as ex:
    res = {s:(p,e) for s,p,e in ex.map(fit, ALL)}

champ = pd.read_csv(SRC/'submission'/'result.csv')
assert champ.sample_id.tolist()==list(ids), 'id order'
champ_time = champ.pred_tap_time_len.to_numpy(float)
old_mean = (res[260927][0][:,1] + res[260928][0][:,1]) / 2.0
base_time = 2.0*champ_time - old_mean          # reconstruct MDV2 baseline time
recon = 0.5*base_time + 0.5*old_mean
diff = np.abs(recon - champ_time).max()
print('CHAMPION SELF-CHECK: max |reconstructed - published| = %.3e' % diff, flush=True)
np.savez_compressed(OUT/'recon.npz', base_time=base_time, old_mean=old_mean, champ_time=champ_time)

iron = champ.pred_tap_iron.to_numpy(float)
cands = {
 'T1_4seed_ProductTime': [260927,260928,260931,260932],
 'T2_6seed_ProductTime': [260927,260928,260931,260932,260933,260934],
 'T3_3seed_ProductTime': [260927,260928,260931],
}
report=[]
tmpl = pd.read_csv(r'D:\AI+钢铁\复赛_test\result_template(1).csv')
assert tmpl.sample_id.tolist()==list(ids), 'template order'
for name, seeds in cands.items():
    m = np.mean([res[s][0][:,1] for s in seeds], axis=0)
    t = 0.5*base_time + 0.5*m
    d = t - champ_time
    df = pd.DataFrame({'sample_id': champ.sample_id.values, 'pred_tap_iron': iron, 'pred_tap_time_len': t})
    assert len(df)==322 and np.isfinite(df.iloc[:,1:].values).all() and (df.iloc[:,1:].values>0).all()
    assert np.array_equal(df.pred_tap_iron.values, iron)
    p = Path(r'D:\AI+钢铁')/f'求放过_{name}_322_submission.zip'
    csvp = OUT/f'{name}.csv'
    with open(csvp,'w',newline='',encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for sid,ir,tt in zip(df.sample_id, df.pred_tap_iron, df.pred_tap_time_len):
            f.write('%s,%.10f,%.10f\n' % (sid,ir,tt))
    if p.exists(): p.unlink()
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z: z.write(csvp, arcname='result.csv')
    chk = zipfile.ZipFile(p); assert chk.namelist()==['result.csv']
    dd = pd.read_csv(pd.io.common.BytesIO(chk.read('result.csv')))
    assert dd.sample_id.tolist()==tmpl.sample_id.tolist() and len(dd)==322
    rec = dict(candidate=name, seeds=seeds, members=len(seeds), zip=str(p), size=p.stat().st_size,
               zip_sha256=sha(p), csv_sha256=sha(csvp),
               time_delta_vs_champion_meanabs=float(np.abs(d).mean()), time_delta_max=float(np.abs(d).max()),
               iron_unchanged=bool(np.array_equal(dd.pred_tap_iron.values, iron)),
               selected_epochs={s: res[s][1] for s in seeds})
    report.append(rec)
    print('%-24s members=%d  mean|dtime|=%.4f max=%.4f  zip=%s' % (name, len(seeds), np.abs(d).mean(), np.abs(d).max(), rec['zip_sha256'][:16]), flush=True)
json.dump(dict(champion_selfcheck_max_abs=float(diff), candidates=report),
          open(OUT/'TIME_CANDIDATES.json','w'), ensure_ascii=False, indent=1)
print('DONE', flush=True)
