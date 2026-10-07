import hashlib, json, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path(r'D:\AI+钢铁\T2_repro_kit')
SRC = Path(r'D:\AI+钢铁\work\repro\time_out')
REPO = Path(r'D:\AI+钢铁\repro_repo')
ZT = Path(r'D:\AI+钢铁\求放过_T2_6seed_ProductTime_322_submission.zip')
if OUT.exists(): shutil.rmtree(OUT)
for d in ('experts','baseline','champion'): (OUT/d).mkdir(parents=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# 1) expert predictions (6) + baseline
seeds=[260927,260928,260931,260932,260933,260934]
for s in seeds: shutil.copy2(SRC/f'pred_{s}.npz', OUT/f'experts/pred_{s}.npz')
with np.load(SRC/'recon.npz') as z:
    np.savez_compressed(OUT/'baseline'/'mdv2_time.npz', base_time=z['base_time'], derived_from='2*champion_time - mean(expert 260927,260928)')
shutil.copy2(REPO/'work'/'structural_dream_20260927_r03_submission'/'submission'/'result.csv', OUT/'champion'/'ProductAugmented_322_result.csv')
# 2) the submitted result.csv  (exact bytes)
z=zipfile.ZipFile(ZT); sub_csv=z.read('result.csv'); (OUT/'result.csv').write_bytes(sub_csv)
sub_sha=hashlib.sha256(sub_csv).hexdigest()
# 3) predict.py  (no training; load-only assembly)
(OUT/'predict.py').write_text('''"""Reproduce 求放过_T2_6seed_ProductTime_322 (official 96.5116) from frozen artefacts.
No training is performed.  Time = 0.5*MDV2 + 0.5*mean(6 experts);  Iron = champion iron (byte-identical)."""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
SEEDS = [260927, 260928, 260931, 260932, 260933, 260934]
def main(out_path=None):
    champ = pd.read_csv(HERE/'champion'/'ProductAugmented_322_result.csv')
    ids = champ['sample_id'].tolist()
    with np.load(HERE/'baseline'/'mdv2_time.npz') as z: base = z['base_time']
    exp=[]
    for s in SEEDS:
        with np.load(HERE/'experts'/f'pred_{s}.npz') as z:
            assert z['pred'].shape == (322,2)
            exp.append(z['pred'])
    time = 0.5*base + 0.5*np.mean([e[:,1] for e in exp], axis=0)
    iron = champ['pred_tap_iron'].to_numpy(float)
    df = pd.DataFrame({'sample_id': ids, 'pred_tap_iron': iron, 'pred_tap_time_len': time})
    p = Path(out_path) if out_path else HERE/'result_reproduced.csv'
    with open(p,'w',newline='',encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\\n')
        for sid,ir,tt in zip(df.sample_id, df.pred_tap_iron, df.pred_tap_time_len):
            f.write('%s,%.10f,%.10f\\n' % (sid,ir,tt))
    return p
if __name__=='__main__':
    p=main(sys.argv[1] if len(sys.argv)>1 else None)
    b=p.read_bytes(); print('wrote', p, len(b), 'bytes  sha256=', hashlib.sha256(b).hexdigest())
''', encoding='utf-8')
(OUT/'verify.py').write_text('''import hashlib
from pathlib import Path
import predict, subprocess, sys
H=Path(__file__).resolve().parent
submitted=(H/'result.csv').read_bytes()
p=predict.main(H/'result_check.csv')
got=p.read_bytes()
print('submitted result.csv :', hashlib.sha256(submitted).hexdigest())
print('reproduced result.csv:', hashlib.sha256(got).hexdigest())
print('BYTE-IDENTICAL:', submitted==got)
sys.exit(0 if submitted==got else 1)
''', encoding='utf-8')
manifest=dict(candidate='求放过_T2_6seed_ProductTime_322',
  official=dict(split='synthetic_round2_v2', samples=322, wmape_iron=0.035057, wmape_time=0.034711, score=96.5116, source='user-reported official feedback'),
  submitted_result_csv_sha256=sub_sha,
  formula='pred_tap_time_len = 0.5*MDV2_time + 0.5*mean(pred_time of experts 260927,260928,260931,260932,260933,260934); pred_tap_iron = champion iron (unchanged)',
  experts={str(s): dict(npz=f'experts/pred_{s}.npz', sha256=sha(OUT/f'experts/pred_{s}.npz')) for s in seeds},
  baseline=dict(npz='baseline/mdv2_time.npz', sha256=sha(OUT/'baseline'/'mdv2_time.npz'),
                derivation='base_time = 2*champion_time - mean(expert_time 260927,260928); verified max|reconstructed-published|=0.0'),
  champion_iron=dict(csv='champion/ProductAugmented_322_result.csv', sha256=sha(OUT/'champion'/'ProductAugmented_322_result.csv')),
  no_training_required=True)
(OUT/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('submitted csv sha256 =', sub_sha)
print('kit built at', OUT)
