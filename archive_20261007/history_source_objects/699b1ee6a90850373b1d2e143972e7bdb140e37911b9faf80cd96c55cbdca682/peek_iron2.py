import zipfile, json
from pathlib import Path
import pandas as pd, io, numpy as np
G = Path(r'D:\AI+钢铁\work\repro\gh')
for nm in ['full-iron-three.zip','full-iron-five.zip']:
    z = zipfile.ZipFile(G/nm)
    print('===', nm)
    for f in ['FROZEN.json','VERIFICATION.json']:
        if f in z.namelist():
            print('---', f); print(json.dumps(json.loads(z.read(f).decode('utf-8')), ensure_ascii=False, indent=1)[:1400])
    df = pd.read_csv(io.BytesIO(z.read('result.csv')))
    print('   result.csv cols=', list(df.columns), 'rows=', len(df))
    print('   iron mean %.4f  time mean %.4f' % (df.pred_tap_iron.mean(), df.pred_tap_time_len.mean()))
