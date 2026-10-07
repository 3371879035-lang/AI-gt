import json, shutil, hashlib, zipfile, subprocess, sys
from pathlib import Path
import numpy as np
X = Path('X:/'); Z = Path('Z:/'); KIT2 = Z/'T2_repro_kit'
OUT = Z/'research'/'overnight_20260929_new'/'T5_best_r6_kit'
if OUT.exists(): shutil.rmtree(OUT)
(OUT/'model'/'experts').mkdir(parents=True); (OUT/'code').mkdir()
MEM = [('base',s) for s in (260927,260928,260931,260932,260933,260934)] + \
      [('w32',260931),('w32',260932),('d3',260931),('d3',260932),('d4',260932),('p4',260932)]
rows = []
for i,(tag,seed) in enumerate(MEM):
    if tag == 'base':
        with np.load(KIT2/'experts'/f'pred_{seed}.npz') as z: arr = z['pred']
    else:
        arr = np.load(X/f'research/overnight_20260929/full/{tag}_{seed}.npz')['pred']
    dst = OUT/'model'/'experts'/f'{i:02d}_{tag}_{seed}.npz'
    np.savez_compressed(dst, pred=arr)
    rows.append(dict(index=i, tag=tag, seed=seed, npz=dst.name, sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
(OUT/'model'/'members.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
shutil.copy2(KIT2/'baseline'/'mdv2_time.npz', OUT/'model'/'mdv2_time.npz')
shutil.copy2(KIT2/'champion'/'ProductAugmented_322_result.csv', OUT/'model'/'champion_iron.csv')
src = Z/'research'/'overnight_20260929_new'/'T5_best_r6_kit'/'code'/'assemble.py'
if not src.exists():
    tmpl = (Z/'driver'/'overnight_z.py').read_text(encoding='utf-8')
    start = tmpl.find('"""Assemble')
    end = tmpl.find("'''.replace(", start) if "'''.replace(" in tmpl[start:] else -1
if True:
    (OUT/'code'/'assemble.py').write_text('''"""Assemble T5_best_r6: Time = 0.5*MDV2 + 0.5*mean(listed experts); Iron = parent iron (byte-identical)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / 'model'
def assemble(out=None):
    members = json.loads((MODEL / 'members.json').read_text(encoding='utf-8'))
    with np.load(MODEL / 'mdv2_time.npz') as z: base = z['base_time'].copy()
    times = []
    for m in members:
        with np.load(MODEL / 'experts' / m['npz']) as z:
            a = z['pred']
            if a.shape != (322, 2): raise ValueError(m['npz'])
            times.append(a[:, 1])
    t = 0.5 * base + 0.5 * np.mean(times, axis=0)
    rows = np.genfromtxt(MODEL / 'champion_iron.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
    iron = np.array([float(x) for x in rows['pred_tap_iron']])
    with (MODEL / 'champion_iron.csv').open(encoding='utf-8-sig') as f:
        ids = [l.split(',')[0] for l in f.read().splitlines()[1:]]
    p = Path(out) if out else Path.cwd() / 'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\\n')
        for sid, ir, tt in zip(ids, iron, t): f.write('%s,%.10f,%.10f\\n' % (sid, ir, tt))
    return p
if __name__ == '__main__':
    q = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    print('wrote', q, hashlib.sha256(q.read_bytes()).hexdigest())
''', encoding='utf-8')
tmp = OUT/'check.csv'
subprocess.run([sys.executable, str(OUT/'code'/'assemble.py'), str(tmp)], check=True, capture_output=True)
ref = zipfile.ZipFile(Z/'T5_best_r6_322_submission.zip').read('result.csv')
print('T5 kit rebuilt: members=%d  BYTE-IDENTICAL to shipped zip: %s' % (len(rows), tmp.read_bytes() == ref))
print('kit path:', OUT)
print('zip sha256:', hashlib.sha256((Z/'T5_best_r6_322_submission.zip').read_bytes()).hexdigest())
