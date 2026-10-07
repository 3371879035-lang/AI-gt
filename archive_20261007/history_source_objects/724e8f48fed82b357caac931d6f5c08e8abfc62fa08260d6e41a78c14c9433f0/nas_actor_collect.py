import json,contextlib,io,base64,hashlib,time
from pathlib import Path
import deploy as d
ROOT=d.ROOT/'architecture_learning';REMOTE=d.REMOTE+'/architecture_learning'
SOURCE=ROOT/'research_actor/pack_feedback.py'
EXPECTED='c9f8c865ea7ea618cc04b341407ff4d74df168d6896fa0afe9e3d86ca6f79763'
assert d.sha(SOURCE)==EXPECTED
d.remote.upload(SOURCE,REMOTE+'/research_actor/'+SOURCE.name)
code='''from pathlib import Path
import json,subprocess,hashlib,base64,sys
p=Path(REMOTE);assert hashlib.sha256((p/'research_actor/pack_feedback.py').read_bytes()).hexdigest()==HASH
r=subprocess.run([sys.executable,'-X','utf8','-B',str(p/'research_actor/pack_feedback.py'),'--mirror',str(p)],cwd=p,capture_output=True,text=True)
assert r.returncode==0,r.stdout+r.stderr
files=['research_actor/LEGAL_FEEDBACK.json','research_actor/PT_STABILITY_ADMISSION.json']
for arm in ['L','U']:
 files+=['research_actor/pt_stability/'+arm+'/COMPLETED.json','runs/'+arm+'/COMPLETED.json','runs/'+arm+'/AUDIT_COMPLETED.json','runs/'+arm+'/EVENTS.jsonl']
payload={}
for rel in files:
 f=p/rel
 if f.is_file():
  b=f.read_bytes();payload[rel]={'sha256':hashlib.sha256(b).hexdigest(),'base64':base64.b64encode(b).decode()}
print(json.dumps(payload))
'''.replace('REMOTE',repr(REMOTE)).replace('HASH',repr(EXPECTED))
with contextlib.redirect_stdout(io.StringIO()): raw=d.call(code)
values=json.loads(raw.decode('utf-8'))
for rel,v in values.items():
 b=base64.b64decode(v['base64']);assert hashlib.sha256(b).hexdigest()==v['sha256']
 target=ROOT/'remote_results'/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
feedback=ROOT/'remote_results/research_actor/LEGAL_FEEDBACK.json'
data=d.read(feedback)
d.write(ROOT/'research_actor/REMOTE_VERIFIED_FEEDBACK_RECEIPT.json',{'path':str(feedback),'sha256':d.sha(feedback),'retrieved_unix':time.time(),'file_shas':{k:v['sha256'] for k,v in values.items()},'all_data_and_artifact_hashes_checked_on_remote':True,'complete_local_checkpoint_retrieval':False})
print(json.dumps({'status':data['status'],'path':str(feedback),'sha256':d.sha(feedback),'bytes':sum(len(base64.b64decode(v['base64'])) for v in values.values()),'science_updates':{k:v.get('counts') for k,v in data['arms'].items()},'actual_train_seconds':{k:v.get('actual_seconds') for k,v in data['arms'].items()}}))
