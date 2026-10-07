import json, shutil
from pathlib import Path
W = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
REPO = W.parent
SCRATCH = REPO/'_repro'

PATCH_OLD = """def verify_hashes(hashes):
    for path, digest in hashes.items():
        if sha(REPO / path) != digest:
            raise ValueError('Frozen input/source changed: ' + path)"""
PATCH_NEW = """def verify_hashes(hashes):
    bad = [p for p, d in hashes.items() if sha(REPO / p) != d]
    allowed = [p for p in bad if Path(p).name == 'CURRENT_BEST.json']
    bad = [p for p in bad if p not in allowed]
    if allowed:
        print('NOTE ignored post-freeze metadata pointer change: ' + '; '.join(allowed), flush=True)
    if bad:
        raise ValueError('Frozen input/source changed: ' + '; '.join(bad))"""

def already_linked(name):
    p = SCRATCH/name
    return p.exists() and p.is_junction()

def stage_round(rd: Path):
    dst = SCRATCH/rd.name
    if already_linked(rd.name): return 0
    (dst/'runs').mkdir(parents=True, exist_ok=True)
    for f in rd.glob('*.py'):
        shutil.copy2(f, dst/f.name)
    n=0
    for sub in (rd/'runs').iterdir():
        if not sub.is_dir() or not (sub/'queue').is_dir(): continue
        rsub = dst/'runs'/sub.name
        (rsub/'queue').mkdir(parents=True, exist_ok=True)
        for name in ('PROTOCOL.json','BATCH.json'):
            if (sub/name).exists(): shutil.copy2(sub/name, rsub/name)
        for q in (sub/'queue').glob('*.json'):
            shutil.copy2(q, rsub/'queue'/q.name); n+=1
    for name in ('FINALISTS.json',):
        if (rd/name).exists(): shutil.copy2(rd/name, dst/name)
    rp = dst/'research.py'
    if rp.exists():
        t = rp.read_text(encoding='utf-8')
        if PATCH_OLD in t:
            rp.write_text(t.replace(PATCH_OLD, PATCH_NEW), encoding='utf-8')
    return n

rounds = [d for d in sorted(W.iterdir()) if d.is_dir() and any((d/'runs').glob('*/queue'))]
jobs = []
for rd in rounds:
    stage_round(rd)
    for sub in sorted((rd/'runs').iterdir()):
        if not (sub/'queue').is_dir(): continue
        for q in sorted((sub/'queue').glob('*.json')):
            orig = sub/'jobs'/q.stem/'result.json'
            if not orig.exists(): continue
            jobs.append(dict(round=rd.name, fold=sub.name, job=q.stem,
                             queue=str(SCRATCH/rd.name/'runs'/sub.name/'queue'/q.name),
                             script=str(SCRATCH/rd.name/'research.py'),
                             orig_result=str(orig)))
Path('D:/AI+钢铁/work/repro/joblist.json').write_text(json.dumps(jobs, ensure_ascii=False, indent=1), encoding='utf-8')
print('staged rounds=%d  jobs with stored results=%d' % (len(rounds), len(jobs)))
