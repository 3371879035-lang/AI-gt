"""Private hash-checked pre-freeze staging, no research worker launch."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from remote import run, upload
sys.path.insert(0,str(ROOT/'source'))
from engine import write, sha
RROOT='/home/ubuntu/ai_gt_gpu_20261003/study_energy_v2'

def main():
    if (ROOT/'FREEZE.json').exists(): raise RuntimeError('Already frozen; no deployment mutation')
    sources=['contracts.py','engine.py','model.py','primitive.py','worker.py']
    packets=json.loads((ROOT/'PACKETS.json').read_text())['entries']
    files=[(ROOT/'source'/n,'source/'+n) for n in sources]
    files += [(ROOT/'input_packets'/e['file'],'input_packets/'+e['file']) for e in packets]
    files += [(ROOT/'model_gate.py','model_gate.py')]
    run('python3 -',f'''import pathlib,json
root=pathlib.Path({RROOT!r})
if root.exists(): raise RuntimeError('Existing stage preserved; no overwrite')
for p in ['source','input_packets','jobs','results','contracts']: (root/p).mkdir(parents=True,exist_ok=True)
print(json.dumps(dict(created=str(root))))
''')
    manifest={}
    for local,relative in files:
        upload(local,RROOT+'/'+relative);manifest[relative]=sha(local)
    raw=run('python3 -',f'''import hashlib,json,pathlib
root=pathlib.Path({RROOT!r})
expected={manifest!r}
actual={{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in expected}}
assert actual==expected
print(json.dumps(dict(verified=True,sha256s=actual)))
''')
    write(ROOT/'STAGING_VERIFIED.json',json.loads(raw))

if __name__=='__main__':main()
