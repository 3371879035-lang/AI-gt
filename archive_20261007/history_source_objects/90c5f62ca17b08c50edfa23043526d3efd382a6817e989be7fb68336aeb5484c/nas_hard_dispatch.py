import argparse,json,hashlib,subprocess
from pathlib import Path
import deploy as d
import nas_dispatch as n
ROOT=n.ROOT;REMOTE=n.REMOTE
def stage():
 p=ROOT/'HARD_PREPARED.json';plan=d.read(p)
 assert plan['status']=='PREPARED_NOT_ADMITTED_NOT_RUNNING'
 archive=ROOT/'hard_private_payload.tar.gz';assert archive.is_file()
 marker=ROOT/'HARD_STAGED.json';assert not marker.exists()
 d.remote.upload(archive,REMOTE+'/hard_payload.tar.gz')
 script='''from pathlib import Path
import tarfile,hashlib,json
p=Path(REMOTE);assert hashlib.sha256((p/'hard_payload.tar.gz').read_bytes()).hexdigest()==HASH
files=[]
with tarfile.open(p/'hard_payload.tar.gz') as z:
 for m in z.getmembers():
  assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts
  b=z.extractfile(m).read();dest=p/m.name
  if dest.exists():assert dest.read_bytes()==b
  else:dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
  files.append(m.name)
print(json.dumps({'payload_sha256':HASH,'files':files,'query_features_only':True,'query_truth_present':False,'training_started':False}))
'''.replace('REMOTE',repr(REMOTE)).replace('HASH',repr(d.sha(archive)))
 marker.write_bytes(d.call(script))
def batch(mode):
 plan=d.read(ROOT/'HARD_PREPARED.json');assert (ROOT/'HARD_STAGED.json').exists()
 assert len(plan['runs'])<=4
 for arm in plan['runs']:
  mf='FREEZE_hard_'+arm+'.json'
  if mode=='gate':
   for dev in ['cpu','cuda']:n.launch('gate',arm,mf,device=dev)
  elif mode=='train':n.launch('hardtrain',arm,mf)
  elif mode=='audit':n.launch('audit',arm,mf)
p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','gate','train','audit']);a=p.parse_args()
if a.mode=='stage':stage()
else:batch(a.mode)
