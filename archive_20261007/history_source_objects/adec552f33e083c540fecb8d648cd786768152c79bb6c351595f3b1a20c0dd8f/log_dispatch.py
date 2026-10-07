"""Execute the already selected output-coordinate causal experiment only."""
from pathlib import Path
import argparse,subprocess,tarfile,time,json
import deploy as d
ROOT=d.ROOT;SUB=ROOT/'log_coordinate'

def stage():
    assert not (SUB/'FREEZE.json').exists(),'Do not refreeze'
    proposal=d.read(ROOT/'actor/NEXT_ACTION.json')
    assert proposal['action']=='ADMIT_LOG_COORDINATE_MAIN_PROBE_AFTER_ENGINEERING_GATES'
    checks=d.read(SUB/'source/TINY_CHECKS.json');assert checks['pass']
    old=d.read(ROOT/'FREEZE.json')
    src={p.name:d.sha(p) for p in sorted((SUB/'source').glob('*.py'))}
    config=dict(old['config']);config.update(arm='L',link='log',wall_seconds=180)
    sources=list(old['sources'])+[{'path':'log_coordinate/source/'+n,'sha256':h} for n,h in src.items()]
    freeze={'schema':'log_coordinate_matched_main_v1','scope':'repeat_f0_inner','config':config,
       'checkpoints':[0]+proposal['checkpoints'],'sources':sources,'source_sha256':src,
       'original_source_sha256':old['source_sha256'],'original_freeze_sha256':d.sha(ROOT/'FREEZE.json'),
       'origin_checkpoint_sha256':proposal['origin_checkpoint']['sha256'],
       'proposal_sha256':d.sha(ROOT/'actor/NEXT_ACTION.json'),'packet_sha256':old['packet_sha256'],
       'packets':old['packets'],'query_truth_uploaded':False,'test_uploaded':False,
       'single_change':'same neural-main initialization with intercept log map and exponential output link',
       'original_risk':'unchanged physical normalized MAE','automatic_continuation':False,
       'max_updates':500,'initial_function_gate':'rtol1e-6, atol1e-5; no bitexact claim',
       'created_unix':time.time()}
    d.write(SUB/'FREEZE.json',freeze)
    d.call('from pathlib import Path\np=Path('+repr(d.REMOTE+'/log_coordinate')+')\nassert not p.exists()\n(p/"source").mkdir(parents=True)\n')
    for n in src:d.remote.upload(SUB/'source'/n,d.REMOTE+'/log_coordinate/source/'+n)
    d.remote.upload(SUB/'FREEZE.json',d.REMOTE+'/log_coordinate/FREEZE.json')
    d.write(SUB/'STAGED.json',{'remote':d.REMOTE+'/log_coordinate','source_sha256':src,'freeze_sha256':d.sha(SUB/'FREEZE.json'),'time':time.time()})

def launch(mode):
    receipt=SUB/(mode.upper()+'_LAUNCH.json');assert not receipt.exists()
    if mode=='train':
        gate=d.read(ROOT/'remote_results/log_coordinate/engineering/L/GATE.json')
        assert gate['pass'] and gate['freeze_sha256']==d.sha(SUB/'FREEZE.json')
        admission={'pass':True,'freeze_sha256':d.sha(SUB/'FREEZE.json'),
           'engineering_gate_sha256':d.sha(ROOT/'remote_results/log_coordinate/engineering/L/GATE.json'),
           'actor_decision_sha256':d.sha(ROOT/'actor/NEXT_ACTION.json'),'time':time.time(),
           'action':'execute matched log-main500; no automatic next phase'}
        d.write(SUB/'ADMISSION.json',admission);d.remote.upload(SUB/'ADMISSION.json',d.REMOTE+'/log_coordinate/ADMISSION.json')
    script='''from pathlib import Path
import subprocess,psutil,json,time
p=Path(REMOTE)/'log_coordinate';mode=MODE
rpath=p/(mode+'_launch.json');assert not rpath.exists()
log=open(p/(mode+'.log'),'wb')
c=subprocess.Popen([PY,'-X','utf8','-B',str(p/'source/log_worker.py'),mode,'--arm','L'],cwd=p.parent,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
v=psutil.Process(c.pid);r={'mode':mode,'pid':v.pid,'created':v.create_time(),'exe':v.exe(),'cmdline':v.cmdline(),'time':time.time()}
rpath.write_text(json.dumps(r,indent=2));print(json.dumps(r))
'''.replace('REMOTE',repr(d.REMOTE)).replace('MODE',repr(mode)).replace('PY',repr(d.PY))
    receipt.write_bytes(d.call(script))

def collect():
    script='''from pathlib import Path
import json,tarfile,psutil,subprocess
p=Path(REMOTE);states=[]
with tarfile.open(p/'log_results.tar.gz','w:gz') as t:
 for section in ['engineering','runs']:
  for f in (p/'log_coordinate'/section).rglob('*'):
   if f.is_file():t.add(f,arcname=f.relative_to(p).as_posix())
 for f in (p/'log_coordinate').glob('*.log'):t.add(f,arcname=f.relative_to(p).as_posix())
for f in (p/'log_coordinate').glob('*_launch.json'):
 r=json.loads(f.read_text());s={'mode':r['mode'],'pid':r['pid'],'same_identity_alive':False}
 try:
  v=psutil.Process(r['pid'])
  if abs(v.create_time()-r['created'])<.01:s['same_identity_alive']=v.exe()==r['exe'] and v.cmdline()==r['cmdline'] and v.status()!=psutil.STATUS_ZOMBIE
 except psutil.NoSuchProcess:pass
 states.append(s)
g=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True)
print(json.dumps({'states':states,'GPU_aggregate':g.stdout.strip(),'files':[str(f.relative_to(p)) for f in (p/'log_coordinate').rglob('*.json')]}))
'''.replace('REMOTE',repr(d.REMOTE))
    (SUB/'LATEST.json').write_bytes(d.call(script))
    target=SUB/'results.tar.gz'
    subprocess.run(['scp',*d.remote.SSH_OPTIONS,d.remote.HOST+':'+d.REMOTE+'/log_results.tar.gz',str(target)],check=True)
    with tarfile.open(target) as z:
        for m in z.getmembers():assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts
        z.extractall(ROOT/'remote_results')

def assemble():
    sub='remote_results/log_coordinate/runs/L/'
    report=d.read(ROOT/sub/'COMPLETED.json');audit=d.read(ROOT/sub/'AUDIT_COMPLETED.json');assert audit['pass']
    freeze=d.read(SUB/'FREEZE.json');artifacts=[]
    def rec(path,role='artifact'):
        r={'path':path,'sha256':d.sha(ROOT/path),'role':role};artifacts.append(r);return {'path':path,'sha256':r['sha256']}
    frec=rec('log_coordinate/FREEZE.json','freeze');arec=rec(sub+'AUDIT_COMPLETED.json','audit')
    for r in freeze['sources']:rec(r['path'],'source')
    rec('FREEZE.json','original_freeze');rec('log_coordinate/ADMISSION.json','admission')
    rows=[]
    for r in report['evaluations']:
        x={'name':r['name'],'step':r['step']}
        for k in ('checkpoint','fit_eval','query_prediction'):
            path='remote_results/'+r[k]['path'];assert d.sha(ROOT/path)==r[k]['sha256'];x[k]=rec(path,k)
        rows.append(x)
    for n in ('EVENTS.jsonl','COMPLETED.json'):rec(sub+n)
    output=ROOT/'COMPLETE_log.json';assert not output.exists()
    d.write(output,{'schema':'raw_model_complete_v1','status':'COMPLETED','freeze':frec,'saved_decoder_audit':arec,'artifacts':artifacts,'evaluations':rows})
    print(json.dumps({'new_updates':report['science_updates'],'points':len(rows),'status':'savedGPU_audited_log_main'}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','gate','train','audit','collect','assemble']);a=p.parse_args()
    if a.mode=='stage':stage()
    elif a.mode=='collect':collect()
    elif a.mode=='assemble':assemble()
    else:launch(a.mode)
