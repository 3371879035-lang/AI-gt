import sys, zipfile, json, io, tempfile
from pathlib import Path
import numpy as np
Z = Path('Z:/'); REPO = Z/'repro_repo'
sys.path.insert(0, str(REPO/'work/v20y_final_20260926'))
import core, joblib
G = Path(r'D:\AI+钢铁\work\repro\gh')
data = REPO/'work/v20y_final_20260926/data'
tr = core.read_train(data); te = core.read_test(data)
for name in ('full-iron-three','full-iron-five'):
    z = zipfile.ZipFile(G/(name+'.zip'))
    tf = Path(tempfile.gettempdir())/f'{name}_v20y.joblib'; tf.write_bytes(z.read('V20Y.joblib'))
    try:
        m = joblib.load(tf)
        X = te.copy(); pred = m.predict(X)
        with np.load(io.BytesIO(z.read([n for n in z.namelist() if n.endswith('TRAINING_EVIDENCE.npz')][0]))) as e:
            base = e['baseline_predictions'].copy()
        p = np.asarray(pred, float)
        print('===', name)
        print('   V20Y reload OK, predict shape', p.shape)
        if p.shape == base.shape:
            d = np.abs(p - base)
            print('   reloaded V20Y vs recorded baseline: max|delta|=%.3g  mean|delta|=%.3g  identical=%s' % (d.max(), d.mean(), bool(np.array_equal(p, base))))
            print('   per column max|d|: iron=%.3g time=%.3g' % (d[:,0].max(), d[:,1].max()))
        else:
            print('   shape mismatch, recorded', base.shape)
    except Exception as ex:
        print('===', name, 'V20Y load/predict failed:', type(ex).__name__, str(ex)[:120])
