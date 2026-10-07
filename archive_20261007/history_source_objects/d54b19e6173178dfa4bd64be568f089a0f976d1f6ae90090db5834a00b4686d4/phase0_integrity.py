import json, hashlib, sys
from pathlib import Path
REPO = Path(r'D:\AI+钢铁\repro_repo')
W = REPO/'work'
def sha(p):
    try: return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except Exception: return None
src_ok=src_bad=src_missing=0
bad_list=[]; miss_list=[]
inp_ok=inp_missing=inp_bad=0
inp_missing_files={}; inp_bad_files={}
nrounds=0; nfolds=0; njobs=0
for rd in sorted(d for d in W.iterdir() if d.is_dir()):
    for fold in sorted((rd/'runs').glob('*')):
        if not (fold/'queue').is_dir(): continue
        pp = fold/'PROTOCOL.json'
        if not pp.exists(): continue
        nfolds+=1
        p = json.loads(pp.read_text(encoding='utf-8'))
        for rel,dg in (p.get('inputs') or {}).items():
            fp = REPO/rel
            if not fp.exists(): inp_missing+=1; inp_missing_files[rel]=inp_missing_files.get(rel,0)+1
            elif sha(fp)!=dg: inp_bad+=1; inp_bad_files[rel]=inp_bad_files.get(rel,0)+1
            else: inp_ok+=1
        for q in sorted((fold/'queue').glob('*.json')):
            rp = fold/'jobs'/q.stem/'result.json'
            if not rp.exists(): continue
            njobs+=1
            r = json.loads(rp.read_text(encoding='utf-8'))
            hashes = (r.get('proposal') or {}).get('source_hashes') or {}
            for rel,dg in hashes.items():
                fp=REPO/rel
                if not fp.exists(): src_missing+=1; miss_list.append(rel)
                elif sha(fp)!=dg: src_bad+=1; bad_list.append(rel)
                else: src_ok+=1
print('rounds-with-queue folds=%d jobs=%d' % (nfolds,njobs))
print('SOURCE hashes: ok=%d  mismatch=%d  missing=%d' % (src_ok,src_bad,src_missing))
for x in sorted(set(bad_list))[:15]: print('   MISMATCH', x)
for x in sorted(set(miss_list))[:15]: print('   MISSING ', x)
print('PROTOCOL inputs: ok=%d  mismatch=%d  missing=%d' % (inp_ok,inp_bad,inp_missing))
for k,v in sorted(inp_bad_files.items()): print('   INPUT MISMATCH %-70s x%d' % (k,v))
for k,v in sorted(inp_missing_files.items()): print('   INPUT MISSING  %-70s x%d' % (k,v))
