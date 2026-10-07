import zipfile, json, hashlib, io
from pathlib import Path
import numpy as np
G = Path(r'D:\AI+钢铁\work\repro\gh')
KIT2 = Path(r'D:\AI+钢铁\T2_repro_kit')
champ = np.genfromtxt(KIT2/'champion'/'ProductAugmented_322_result.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
champ_time = np.array([float(x) for x in champ['pred_tap_time_len']]); champ_iron = np.array([float(x) for x in champ['pred_tap_iron']])
for name in ('full-iron-three','full-iron-five'):
    p = G/(name+'.zip'); z = zipfile.ZipFile(p)
    meta = json.loads(z.read('FROZEN.json').decode('utf-8'))
    fit = json.loads(z.read('FIT_METADATA.json').decode('utf-8'))
    ver = json.loads(z.read('VERIFICATION.json').decode('utf-8'))
    print('===', name)
    print('   FROZEN keys:', list(meta)[:6], '| source:', str(meta.get('source'))[-46:])
    print('   FIT_METADATA keys:', list(fit)[:12])
    print('   alpha:', fit.get('alpha'), '| verification:', {k: ver.get(k) for k in ('variant','rows','model_reload_max_abs','tree_reload_exact','time_fields_exact','submitted')})
    csvp = [n for n in z.namelist() if n.endswith('result.csv')][0]
    d = np.genfromtxt(io.BytesIO(z.read(csvp)), delimiter=',', dtype=None, encoding='utf-8', names=True)
    t = np.array([float(x) for x in d['pred_tap_time_len']]); ir = np.array([float(x) for x in d['pred_tap_iron']])
    print('   csv rows=%d  time==champion:%s (max|d|=%.3g)  iron==champion:%s (mean|d|=%.4f)' % (
        len(t), bool(np.array_equal(t, champ_time)), float(np.abs(t-champ_time).max()),
        bool(np.array_equal(ir, champ_iron)), float(np.abs(ir-champ_iron).mean())))
    ev = [n for n in z.namelist() if n.endswith('TRAINING_EVIDENCE.npz')]
    if ev:
        with np.load(io.BytesIO(z.read(ev[0]))) as e:
            print('   evidence arrays:', {k: tuple(e[k].shape) for k in e.files})
    for f in ('tree_260927.pt','tree_260928.pt','V20Y.joblib'):
        b = z.read(f); print('   %-16s %8d B  sha256 %s' % (f, len(b), hashlib.sha256(b).hexdigest()[:16]))
