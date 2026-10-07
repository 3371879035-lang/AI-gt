import zipfile, io, hashlib, json, shutil
from pathlib import Path
import pandas as pd, numpy as np
G = Path(r'D:\AI+钢铁\work\repro\gh'); DST = Path(r'D:\AI+钢铁')
tmpl = pd.read_csv(r'D:\AI+钢铁\复赛_test\result_template(1).csv')
W = Path(r'D:\AI+钢铁\repro_repo\work')
prod = pd.read_csv(W/'structural_dream_20260927_r03_submission'/'submission'/'result.csv')

# 1) precision check: Codex original csv vs my re-serialised
for src, myname in (('full-iron-five.zip','C1_R20IronOOF5_ProductTime'), ('full-iron-three.zip','C2_R19IronOOF3_ProductTime')):
    z=zipfile.ZipFile(G/src); inner=[n for n in z.namelist() if n.endswith('.zip')][0]
    raw_inner = z.read(inner)
    zz=zipfile.ZipFile(io.BytesIO(raw_inner))
    codex_csv = pd.read_csv(io.BytesIO(zz.read('result.csv')))
    my_csv = pd.read_csv(io.BytesIO(zipfile.ZipFile(DST/f'求放过_{myname}_322_submission.zip').read('result.csv')))
    d = np.abs(codex_csv.pred_tap_iron.values - my_csv.pred_tap_iron.values).max()
    dt= np.abs(codex_csv.pred_tap_time_len.values - my_csv.pred_tap_time_len.values).max()
    print('%-30s my-reserialise vs Codex-original: max|diron|=%.3e max|dtime|=%.3e' % (myname, d, dt))
    # ship Codex exact bytes
    out = DST/f'求放过_{myname}_322_submission.zip'
    if out.exists(): out.unlink()
    out.write_bytes(raw_inner)
    zzz=zipfile.ZipFile(out); assert zzz.namelist()==['result.csv']
    d2=pd.read_csv(io.BytesIO(zzz.read('result.csv')))
    assert d2.sample_id.tolist()==tmpl.sample_id.tolist() and len(d2)==322
    print('   shipped EXACT Codex bytes: %s  size=%d  zip_sha256=%s' % (out.name, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest()[:16]))
