import json, shutil, hashlib, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
T2 = Path(r'D:\AI+钢铁\T2_repro_kit'); T4 = Path(r'D:\AI+钢铁\research\t4'); D = Path(r'D:\AI+钢铁')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
with np.load(T2/'baseline'/'mdv2_time.npz') as z: base_time = z['base_time']
def experts(seed): 
    with np.load(T2/'experts'/f'pred_{seed}.npz') as z: return z['pred']
members = {
 'T4a_8seed_w24':      [('base',s) for s in (260927,260928,260931,260932,260933,260934)] + [('w24',260931),('w24',260932)],
 'T4b_8seed_d3':       [('base',s) for s in (260927,260928,260931,260932,260933,260934)] + [('d3',260931),('d3',260932)],
 'T4c_10seed_w24d3':   [('base',s) for s in (260927,260928,260931,260932,260933,260934)] + [('w24',260931),('w24',260932),('d3',260931),('d3',260932)],
 'T4d_12seed_w24d3p2': [('base',s) for s in (260927,260928,260931,260932,260933,260934)] + [('w24',260931),('w24',260932),('d3',260931),('d3',260932),('p2',260931),('p2',260932)],
}
for name, mem in members.items():
    kit = Path(r'D:\AI+钢铁\research')/(name+'_kit')
    if kit.exists(): shutil.rmtree(kit)
    (kit/'model'/'experts').mkdir(parents=True); (kit/'code').mkdir()
    rows = []
    for i,(tag,seed) in enumerate(mem):
        src = T2/'experts'/f'pred_{seed}.npz' if tag=='base' else T4/f'{tag}_{seed}.npz'
        dst = kit/'model'/'experts'/f'{i:02d}_{tag}_{seed}.npz'
        shutil.copy2(src, dst)
        rows.append(dict(index=i, tag=tag, seed=seed, npz=dst.name, sha256=sha(dst)))
    (kit/'model'/'members.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    shutil.copy2(T2/'baseline'/'mdv2_time.npz', kit/'model'/'mdv2_time.npz')
    shutil.copy2(T2/'champion'/'ProductAugmented_322_result.csv', kit/'model'/'champion_iron.csv')
    (kit/'code'/'assemble.py').write_text('''"""Assemble candidate "__NAME__": Time = 0.5*MDV2 + 0.5*mean(all listed experts); Iron = parent iron (unchanged)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; MODEL = HERE.parent/'model'
def assemble(out=None):
    members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
    with np.load(MODEL/'mdv2_time.npz') as z: base = z['base_time'].copy()
    times = []
    for m in members:
        with np.load(MODEL/'experts'/m['npz']) as z:
            a = z['pred']
            if a.shape != (322,2): raise ValueError(m['npz'])
            times.append(a[:,1])
    t = 0.5*base + 0.5*np.mean(times, axis=0)
    iron = np.array([float(x) for x in np.genfromtxt(MODEL/'champion_iron.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)['pred_tap_iron']])
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig') as f:
        ids = [l.split(',')[0] for l in f.read().splitlines()[1:]]
    p = Path(out) if out else Path.cwd()/'result.csv'
    with open(p,'w',newline='',encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\\n')
        for sid, ir, tt in zip(ids, iron, t): f.write('%s,%.10f,%.10f\\n' % (sid, ir, tt))
    return p
if __name__=='__main__':
    q = assemble(sys.argv[1] if len(sys.argv)>1 else None)
    print('wrote', q, 'sha256', hashlib.sha256(q.read_bytes()).hexdigest())
'''.replace('__NAME__', name), encoding='utf-8')
    # verify against the shipped submission zip
    zp = D/f'求放过_{name}_322_submission.zip'
    z = zipfile.ZipFile(zp); ref = z.read('result.csv')
    tmp = kit/'result_check.csv'
    subprocess.run([sys.executable, str(kit/'code'/'assemble.py'), str(tmp)], check=True, capture_output=True)
    ok = tmp.read_bytes() == ref
    print('%-22s members=%2d  kit-verify BYTE-IDENTICAL=%s' % (name, len(mem), ok))

