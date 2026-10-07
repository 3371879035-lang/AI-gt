"""Freeze the 29-member union dream pool as a submission kit: Time = 0.5*MDV2 + 0.5*mean(members).
Iron column is byte-identical to the frozen champion. Verifies byte-identical reassembly."""
import os, json, hashlib, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
Z = Path('Z:/'); ROOT = Z/'research'/'lineUnion'
KITS = [Z/'research'/'a4'/'T5_best_r400_kit', Z/'research'/'a5'/'T5_best_r400_kit', Z/'research'/'overnight_a3'/'T5_best_r400_kit',
        Z/'research'/'overnight_20260929_new'/'T5_best_r400_kit', Z/'research'/'overnight_20260929_new'/'T5_best_r6_kit', Z/'research'/'T5_A4best_kit']
FL = ('dev0','dev1','dev2'); POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Path('X:/research/overnight_20260929/pool'), Z/'research'/'a4'/'pool', Z/'research'/'a3'/'pool']
OUT = ROOT/'T5_union29_kit'; MODEL = OUT/'model'; E = MODEL/'experts'
if OUT.exists(): shutil.rmtree(OUT)
(MODEL/'experts').mkdir(parents=True); (OUT/'code').mkdir(parents=True); (OUT/'evidence').mkdir(parents=True)
src_iron = {k: hashlib.sha256((k/'model'/'champion_iron.csv').read_bytes()).hexdigest() for k in KITS}
assert len(set(src_iron.values())) == 1, ('champion_iron mismatch', src_iron)
mdv2_src = KITS[0]/'model'/'mdv2_time.npz'
shutil.copy2(mdv2_src, MODEL/'mdv2_time.npz'); shutil.copy2(KITS[0]/'model'/'champion_iron.csv', MODEL/'champion_iron.csv')
mem, seen = [], set()
for k in KITS:
    for m in json.loads((k/'model'/'members.json').read_text(encoding='utf-8')):
        key = (m['tag'], m['seed'])
        if key in seen: continue
        if any(not any((p/('%s__%s__%s.npz' % (m['tag'], m['seed'], f2))).exists() for p in POOLS) for f2 in FL): continue  # fold-evidence filter
        f = k/'model'/'experts'/m['npz']
        with np.load(f) as z: p = z['pred'].copy()
        if p.shape != (322, 2): continue
        seen.add(key)
        name = '%02d_%s_%d.npz' % (len(mem), m['tag'], m['seed'])
        np.savez_compressed(E/name, pred=p)
        mem.append({'index': len(mem), 'tag': m['tag'], 'seed': m['seed'], 'npz': name,
                    'sha256': hashlib.sha256((E/name).read_bytes()).hexdigest(), 'source_kit': k.name,
                    'source_npz': m['npz']})
(MODEL/'members.json').write_text(json.dumps(mem, ensure_ascii=False, indent=1), encoding='utf-8')
(hashlib.sha256(b'').hexdigest())
OUT.joinpath('code').joinpath('assemble.py').write_text('''"""Assemble T5_union29: Time = 0.5*MDV2 + 0.5*equal-weight mean of the 29 frozen dream-pool members.
Iron column comes byte-identical from the frozen champion CSV. No training at assembly time.
PC/RRSI layers: measured marginal <=0.0005 s (same-weights ablations, 3 local folds) -> not applied."""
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
            if a.shape != (322, 2): raise ValueError(m['npz'])
            times.append(a[:, 1])
    t = 0.5*base + 0.5*np.mean(times, axis=0)
    rows = np.genfromtxt(MODEL/'champion_iron.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
    iron = np.array([float(x) for x in rows['pred_tap_iron']])
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig') as f:
        ids = [l.split(',')[0] for l in f.read().splitlines()[1:]]
    p = Path(out) if out else Path.cwd()/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\\n')
        for sid, ir, tt in zip(ids, iron, t): f.write('%s,%.10f,%.10f\\n' % (sid, ir, tt))
    return p
if __name__ == '__main__':
    q = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    print('wrote', q, hashlib.sha256(q.read_bytes()).hexdigest())
''', encoding='utf-8')
ev = json.loads((ROOT/'lineUnion_results.json').read_text(encoding='utf-8'))
(OUT/'evidence'/'fold_evidence.json').write_text(json.dumps({'variant': 'union_equal', 'members': len(mem),
    'fold_delta_seconds_vs_base6_parent': ev['union_equal']['delta'], 't': ev['union_equal']['t'],
    'pooled_delta_fold_space': ev['union_equal']['pooled'],
    'deployment_space_note': 'deployment time = 0.5*MDV2 + 0.5*pool mean, so the expectation is halved',
    'rpsi_weights_variant': ev['union_w_shrink0.5'], 'pc_ablation_note': 'K=0 vs K=3 same weights: <=0.0005 s on 3 folds'},
    ensure_ascii=False, indent=1), encoding='utf-8')
a = Path(sys.argv[1] if len(sys.argv) > 1 else (ROOT/'verify_a.csv'))
b = ROOT/'verify_b.csv'
subprocess.run([sys.executable, str(OUT/'code'/'assemble.py'), str(a)], check=True)
subprocess.run([sys.executable, str(OUT/'code'/'assemble.py'), str(b)], check=True)
ha, hb = hashlib.sha256(a.read_bytes()).hexdigest(), hashlib.sha256(b.read_bytes()).hexdigest()
print('bytes_identical_rerun', ha == hb, ha)
import csv as _csv
def col(p, i):
    with open(p, encoding='utf-8-sig', newline='') as fh: return [r[i] for r in list(_csv.reader(fh))[1:]]
ref = Z/'repro_repo'/'work'/'structural_dream_20260927_r03_submission'/'champion'
a4zip = ROOT.parent.parent/'AI+钢铁1'
import zipfile
with zipfile.ZipFile(Path('D:/AI+钢铁1/T5_A4_final_322_submission.zip')) as zf:
    open(ROOT/'a4ref.csv','wb').write(zf.read('result.csv'))
print('iron_column_identical_to_A4_final', col(a, 1) == col(ROOT/'a4ref.csv', 1))
print('ids_identical', col(a, 0) == col(ROOT/'a4ref.csv', 0))
print('time column differs by mean abs (s):', float(np.mean(np.abs(np.array(col(a,2), float) - np.array(col(ROOT/'a4ref.csv',2), float)))))
(OUT/'evidence'/'verify.json').write_text(json.dumps({'sha256_result.csv': ha, 'bytes_identical_rerun': ha == hb,
    'iron_identical_to_A4_final': col(a,1) == col(ROOT/'a4ref.csv',1), 'ids_identical': col(a,0) == col(ROOT/'a4ref.csv',0),
    'members': len(mem)}, indent=1), encoding='utf-8')
import zipfile as _z
zp = Path('D:/AI+钢铁1/求放过_T5_union29_322_submission.zip')
with _z.ZipFile(zp, 'w', _z.ZIP_DEFLATED) as zf: zf.write(a, 'result.csv')
print('submission_zip', zp, hashlib.sha256(zp.read_bytes()).hexdigest())
print('result_sha_in_zip', hashlib.sha256(_z.ZipFile(zp).read('result.csv')).hexdigest())
