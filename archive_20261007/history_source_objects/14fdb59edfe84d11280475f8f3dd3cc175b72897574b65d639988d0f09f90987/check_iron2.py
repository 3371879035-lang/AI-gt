import zipfile, json, io, numpy as np
from pathlib import Path
G = Path(r'D:\AI+钢铁\work\repro\gh')
for name in ('full-iron-three','full-iron-five'):
    z = zipfile.ZipFile(G/(name+'.zip'))
    fit = json.loads(z.read('FIT_METADATA.json').decode('utf-8'))
    alpha = fit['alpha']
    with np.load(io.BytesIO(z.read([n for n in z.namelist() if n.endswith('TRAINING_EVIDENCE.npz')][0]))) as e:
        base = e['baseline_predictions'].copy(); cand = e['candidate_predictions'].copy()
    d = np.genfromtxt(io.BytesIO(z.read([n for n in z.namelist() if n.endswith('result.csv')][0])), delimiter=',', dtype=None, encoding='utf-8', names=True)
    csv_iron = np.array([float(x) for x in d['pred_tap_iron']]); csv_time = np.array([float(x) for x in d['pred_tap_time_len']])
    blend = (1-alpha)*base[:,0] + alpha*cand[:,0]
    print('===', name, ' alpha=', round(alpha,6))
    print('   blend vs CSV iron : max|d|=%.3g  mean|d|=%.3g  identical=%s' % (np.abs(blend-csv_iron).max(), np.abs(blend-csv_iron).mean(), bool(np.array_equal(blend, csv_iron))))
    print('   recorded candidate iron vs CSV iron: max|d|=%.3g' % np.abs(cand[:,0]-csv_iron).max())
    # reload the serialized artefacts
    import torch, joblib
    ok = {}
    for f in ('tree_260927.pt','tree_260928.pt'):
        try:
            o = torch.load(io.BytesIO(z.read(f)), map_location='cpu', weights_only=False)
            ok[f] = type(o).__name__
        except Exception as ex:
            ok[f] = 'ERR ' + str(ex)[:60]
    try:
        joblib_bytes = z.read('V20Y.joblib')
        import tempfile, os
        tf = Path(tempfile.gettempdir())/'v20y_tmp.joblib'; tf.write_bytes(joblib_bytes)
        m = joblib.load(tf); ok['V20Y.joblib'] = type(m).__name__
    except Exception as ex:
        ok['V20Y.joblib'] = 'ERR ' + str(ex)[:60]
    print('   reload:', ok)
