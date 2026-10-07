"""Consume one actual actor decision, retaining the original scientific state."""
from pathlib import Path
import argparse,json,subprocess,tarfile,time
import deploy as d
ROOT=d.ROOT

def stage():
    p=ROOT/'continuation';assert not (p/'ADMISSION.json').exists(),'Single new admission only'
    actor=ROOT/'actor/MAIN_FEEDBACK_DECISION.json';decision=d.read(actor);freeze=d.read(ROOT/'FREEZE.json')
    assert decision['action']=='CONTINUE_MAIN_FROM_COMPLETE_STATE'
    assert (decision['from_step'],decision['to_step'])==(500,2000)
    assert d.sha(ROOT/'SCORE.json')==decision['score_sha256']
    for ev in decision['feedback']:assert d.sha(ev['path'])==ev['sha256']
    assert decision['source_freeze_sha256']==d.sha(ROOT/'FREEZE.json')
    assert d.sha(ROOT/'remote_results'/decision['origin_checkpoint']['path'])==decision['origin_checkpoint']['sha256']
    (p/'DECISION.json').write_bytes(actor.read_bytes())
    admission={'pass':True,'time':time.time(),'freeze_sha256':d.sha(ROOT/'FREEZE.json'),
      'decision_sha256':d.sha(p/'DECISION.json'),'actor_decision_sha256':d.sha(actor),
      'continuation_worker_sha256':d.sha(p/'continuation_worker.py'),
      'source_sha256':freeze['source_sha256'],'packet_sha256':freeze['packet_sha256'],
      'origin_checkpoint_sha256':decision['origin_checkpoint']['sha256'],
      'actual_action':'consume independent actor choice; restore500 then execute1500 additional updates',
      'scope_note':'fullV16 comparison is verified query only; actor phrase about fullV16 training error is not supported and is not used as evidence'}
    d.write(p/'ADMISSION.json',admission)
    d.call('from pathlib import Path\np=Path('+repr(d.REMOTE+'/continuation')+')\nassert not p.exists(), "Independent continuation already exists"\np.mkdir()\n')
    for n in ('continuation_worker.py','DECISION.json','ADMISSION.json'):d.remote.upload(p/n,d.REMOTE+'/continuation/'+n)
    d.write(p/'STAGED.json',{'admission_sha256':d.sha(p/'ADMISSION.json'),'remote':d.REMOTE+'/continuation','time':time.time()})

def launch(mode):
    p=ROOT/'continuation';receipt=p/(mode.upper()+'_LAUNCH.json');assert not receipt.exists()
    script='''from pathlib import Path
import subprocess,psutil,json,time
p=Path(REMOTE);mode=MODE
receipt=p/'continuation'/(mode+'_launch.json');assert not receipt.exists()
log=open(p/'continuation'/(mode+'.log'),'wb')
c=subprocess.Popen([PY,'-X','utf8','-B',str(p/'continuation/continuation_worker.py'),mode,'--decision','continuation/DECISION.json'],cwd=p,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
v=psutil.Process(c.pid)
r={'mode':mode,'pid':v.pid,'created':v.create_time(),'exe':v.exe(),'cmdline':v.cmdline(),'time':time.time()}
receipt.write_text(json.dumps(r,indent=2));print(json.dumps(r))
'''.replace('REMOTE',repr(d.REMOTE)).replace('MODE',repr(mode)).replace('PY',repr(d.PY))
    receipt.write_bytes(d.call(script))

def collect():
    script='''from pathlib import Path
import json,tarfile,psutil,subprocess
p=Path(REMOTE);states=[]
with tarfile.open(p/'continuation_results.tar.gz','w:gz') as t:
 for f in (p/'continuation/run').rglob('*'):
  if f.is_file():t.add(f,arcname=f.relative_to(p).as_posix())
 for f in (p/'continuation').glob('*.log'):t.add(f,arcname=f.relative_to(p).as_posix())
for f in (p/'continuation').glob('*_launch.json'):
 r=json.loads(f.read_text());s={'mode':r['mode'],'pid':r['pid'],'same_identity_alive':False}
 try:
  v=psutil.Process(r['pid'])
  if abs(v.create_time()-r['created'])<.01:s['same_identity_alive']=v.exe()==r['exe'] and v.cmdline()==r['cmdline'] and v.status()!=psutil.STATUS_ZOMBIE
 except psutil.NoSuchProcess:pass
 states.append(s)
g=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True)
print(json.dumps({'states':states,'GPU_aggregate':g.stdout.strip(),'files':[str(f.relative_to(p)) for f in (p/'continuation/run').glob('*.json')]}))
'''.replace('REMOTE',repr(d.REMOTE))
    (ROOT/'continuation/LATEST.json').write_bytes(d.call(script))
    target=ROOT/'continuation/results.tar.gz'
    subprocess.run(['scp',*d.remote.SSH_OPTIONS,d.remote.HOST+':'+d.REMOTE+'/continuation_results.tar.gz',str(target)],check=True)
    with tarfile.open(target) as z:
        for m in z.getmembers():assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts
        z.extractall(ROOT/'remote_results')

def assemble():
    sub='remote_results/continuation/run/'
    report=d.read(ROOT/sub/'COMPLETED.json');audit=d.read(ROOT/sub/'AUDIT_COMPLETED.json')
    assert audit['pass'] and report['origin_restore_exact'] and report['science_updates']==1500
    admission=d.read(ROOT/'continuation/ADMISSION.json')
    assert audit['binding']['admission_sha256']==d.sha(ROOT/'continuation/ADMISSION.json')
    assert audit['binding']['decision_sha256']==d.sha(ROOT/'continuation/DECISION.json')
    assert audit['binding']['continuation_worker_sha256']==d.sha(ROOT/'continuation/continuation_worker.py')
    frozen=d.read(ROOT/'FREEZE.json');artifacts=[]
    def rec(path,role='artifact'):
        r={'path':path,'sha256':d.sha(ROOT/path),'role':role};artifacts.append(r);return {'path':path,'sha256':r['sha256']}
    frec=rec('FREEZE.json','freeze');arec=rec(sub+'AUDIT_COMPLETED.json','audit')
    for r in frozen['sources']:rec(r['path'],'source')
    for n in ('DECISION.json','ADMISSION.json','continuation_worker.py'):rec('continuation/'+n,'continuation_control')
    rows=[]
    for r in report['evaluations']:
        x={'name':r['name'],'step':r['step']}
        for k in ('checkpoint','fit_eval','query_prediction'):
            path='remote_results/'+r[k]['path'];assert d.sha(ROOT/path)==r[k]['sha256'];x[k]=rec(path,k)
        rows.append(x)
    for n in ('EVENTS.jsonl','COMPLETED.json'):rec(sub+n)
    output=ROOT/'COMPLETE_main2.json';assert not output.exists()
    d.write(output,{'schema':'raw_model_complete_v1','status':'COMPLETED','freeze':frec,
       'saved_decoder_audit':arec,'artifacts':artifacts,'evaluations':rows})
    print(json.dumps({'new_updates':1500,'cumulative_updates':2000,'new_saved_points':len(rows),'actor_decision_consumed':True}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','train','audit','collect','assemble']);a=p.parse_args()
    if a.mode=='stage':stage()
    elif a.mode=='collect':collect()
    elif a.mode=='assemble':assemble()
    else:launch(a.mode)
