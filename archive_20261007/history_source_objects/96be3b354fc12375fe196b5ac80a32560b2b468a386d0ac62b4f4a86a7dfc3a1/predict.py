"""Reproduce 求放过_T2_6seed_ProductTime_322 (official 96.5116) from frozen artefacts.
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
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for sid,ir,tt in zip(df.sample_id, df.pred_tap_iron, df.pred_tap_time_len):
            f.write('%s,%.10f,%.10f\n' % (sid,ir,tt))
    return p
if __name__=='__main__':
    p=main(sys.argv[1] if len(sys.argv)>1 else None)
    b=p.read_bytes(); print('wrote', p, len(b), 'bytes  sha256=', hashlib.sha256(b).hexdigest())
