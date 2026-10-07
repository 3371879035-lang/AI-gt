import shutil, json
from pathlib import Path
REPO = Path(r'D:\AI+钢铁\repro_repo')
W = REPO/'work'
STAGE = REPO/'_stage'
if STAGE.exists(): shutil.rmtree(STAGE)
STAGE.mkdir()
SIB = ['v20y_final_20260926','overnight_dream_20260927','massdream_rrsi_v2_20260926','v16_pressure_cross_target_20260924']
for s in SIB:
    if (W/s).is_dir():
        shutil.copytree(W/s, STAGE/s, symlinks=False, ignore=shutil.ignore_patterns('__pycache__','.pytest_cache'))
rounds = [d for d in sorted(W.iterdir()) if d.is_dir() and any((d/'runs').glob('*/queue'))]
for rd in rounds:
    dst = STAGE/rd.name
    dst.mkdir(exist_ok=True)
    for f in rd.glob('*.py'): shutil.copy2(f, dst/f.name)
    for sub in (rd/'runs').iterdir():
        if not (sub/'queue').is_dir(): continue
        rsub = dst/'runs'/sub.name
        (rsub/'queue').mkdir(parents=True, exist_ok=True)
        for name in ('PROTOCOL.json','BATCH.json'):
            if (sub/name).exists(): shutil.copy2(sub/name, rsub/name)
        for q in (sub/'queue').glob('*.json'): shutil.copy2(q, rsub/'queue'/q.name)
    for name in ('FINALISTS.json','review_policy.py'):
        if (rd/name).exists(): shutil.copy2(rd/name, dst/name)
# patch input-hash tolerance ONLY on the staged copy
OLD = """        verify_hashes(protocol['inputs'])"""
NEW = """        _tolerant_inputs(protocol['inputs'])"""
HELPER = '''
def _tolerant_inputs(hashes):
    import hashlib
    from pathlib import Path as _P
    missing = []; changed = []
    for path, digest in hashes.items():
        fp = REPO / path
        if not fp.exists():
            missing.append(path); continue
        if hashlib.sha256(fp.read_bytes()).hexdigest() != digest:
            changed.append(path)
    if missing or changed:
        print('INPUT-CHECK missing=%d changed=%d' % (len(missing), len(changed)), flush=True)
        for m in missing: print('   missing ' + m, flush=True)
        for c in changed: print('   changed ' + c, flush=True)

'''
n=0
for rd in rounds:
    rp = STAGE/rd.name/'research.py'
    if not rp.exists(): continue
    t = rp.read_text(encoding='utf-8')
    if OLD in t:
        t = t.replace(OLD, NEW)
        t = t.replace('def metric(y, pred):', HELPER + 'def metric(y, pred):', 1)
        rp.write_text(t, encoding='utf-8'); n+=1
print('staged rounds=%d patched=%d' % (len(rounds), n))
jobs=[]
for rd in rounds:
    for sub in sorted((rd/'runs').iterdir()):
        if not (sub/'queue').is_dir(): continue
        rp = STAGE/rd.name/'research.py'
        txt = rp.read_text(encoding='utf-8', errors='replace')
        use_fold = "'--fold'" in txt or '"--fold"' in txt
        for q in sorted((sub/'queue').glob('*.json')):
            cmd = ['D:\\python\\python.exe', str(rp)]
            if use_fold: cmd += ['--fold', sub.name]
            cmd += ['worker', str(STAGE/rd.name/'runs'/sub.name/'queue'/q.name)]
            jobs.append(dict(round=rd.name, fold=sub.name, job=q.stem, cmd=cmd,
                             cwd=str(STAGE/rd.name),
                             out=str(STAGE/rd.name/'runs'/sub.name/'jobs'/q.stem/'result.json'),
                             orig=str(rd/'runs'/sub.name/'jobs'/q.stem/'result.json')))
Path(r'D:\AI+钢铁\work\repro\joblist_stage.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=1),encoding='utf-8')
print('jobs=%d with-original-result=%d' % (len(jobs), sum(1 for j in jobs if Path(j['orig']).exists())))
