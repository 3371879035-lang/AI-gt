"""Copy immutable local inputs; do not revive the closed previous session."""
from pathlib import Path
import hashlib, json, shutil

ROOT = Path(__file__).resolve().parent
PREVIOUS = Path(r'D:\AI+钢铁2\research\20261003_until11')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def main():
    items=['data/dataset.npz','data/protocol.json','worker_template.py']
    for fold in ('dev0','dev1'):
        items += [f'data/parents_w07/{fold}/predictions.npz', f'data/parents_w07/{fold}/metadata.json',
                  f'data/warm_experts/{fold}/manifest.json']
    provenance=[]
    for relative in items:
        src, dst = PREVIOUS/relative, ROOT/relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists(): shutil.copyfile(src,dst)
        if sha(dst) != sha(src): raise ValueError('Immutable input differs: '+relative)
        provenance.append(dict(source=str(src),copy=str(dst),sha256=sha(dst)))
    if sha(ROOT/'data/dataset.npz') != 'bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841':
        raise ValueError('Unexpected official training dataset')
    for name in ('logs','status','results','artifacts','snapshots','jobs','proposals','feedback_snapshots'):
        (ROOT/name).mkdir(exist_ok=True)
    put(ROOT/'INPUT_PROVENANCE.json',dict(copied_inputs=provenance, official_training_only=True,
        old_session_closed=True, previous_session_read_only=True,
        reused_development_partitions=True, warm_weight_paths='Read-only original local fold checkpoints; not deployment teachers',
        original_archive_evidence=str(PREVIOUS/'INPUT_PROVENANCE.json')))
    print(json.dumps(dict(copied=len(provenance),root=str(ROOT)), ensure_ascii=False))

if __name__=='__main__': main()
