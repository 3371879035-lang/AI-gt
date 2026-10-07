"""Upload only source and legal FIT packets into the private user GPU instance."""
import hashlib
import json
import tarfile
from pathlib import Path
from remote import run,upload

ROOT=Path(__file__).resolve().parent
REMOTE='/home/ubuntu/ai_gt_gpu_20261003/study_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    if (ROOT/'DEPLOYED.json').exists():raise RuntimeError('Deployment recorded; inspect remote state before repeating')
    packets=json.loads((ROOT/'input_packets/PACKETS.json').read_text())
    files=list((ROOT/'source').glob('*.py'))+list((ROOT/'input_packets').glob('*.pt'))+ [ROOT/'input_packets/PACKETS.json']
    archive=ROOT/'private_gpu_bundle.tar.gz'
    with tarfile.open(archive,'w:gz') as tf:
        for f in files:tf.add(f,arcname=f.relative_to(ROOT).as_posix(),recursive=False)
    upload(archive,'/home/ubuntu/ai_gt_gpu_20261003/private_gpu_bundle.tar.gz')
    manifest={f.relative_to(ROOT).as_posix():sha(f) for f in files}
    script=f'''import hashlib,json,tarfile,pathlib
root=pathlib.Path({REMOTE!r})
if root.exists():raise RuntimeError('New deployment root exists; no overwrite')
root.mkdir()
with tarfile.open('/home/ubuntu/ai_gt_gpu_20261003/private_gpu_bundle.tar.gz','r:gz') as tf:
 for m in tf.getmembers():
  if not m.isfile():raise RuntimeError('Nonregular archive member')
  target=root/m.name
  if not target.resolve().is_relative_to(root.resolve()):raise RuntimeError('Archive traversal')
  target.parent.mkdir(parents=True,exist_ok=True)
  target.write_bytes(tf.extractfile(m).read())
for rel,h in {manifest!r}.items():
 assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==h,rel
(root/'jobs').mkdir();(root/'results').mkdir()
print(json.dumps(dict(upload_all_files_exact=True,query_truth_uploaded=False,files=len({manifest!r}))))
'''
    raw=run('python3 -',script)
    (ROOT/'DEPLOYED.json').write_text(json.dumps(dict(remote_root=REMOTE,files=manifest,
        archive_sha256=sha(archive),receipt=json.loads(raw),query_truth_only_local=True),indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
