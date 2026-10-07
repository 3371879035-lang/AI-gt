"""Pinned-SSH finite NAS admission, collection and archival. No hidden labels."""
from pathlib import Path
import argparse, hashlib, json, subprocess, tarfile, time, shutil
from datetime import datetime, timezone
import deploy as d

ROOT = d.ROOT/'architecture_learning'
REMOTE = d.REMOTE+'/architecture_learning'
SOURCE = ROOT/'source'
def now(): return datetime.now(timezone.utc).isoformat()
def evidence(path): return {'path':str(path),'sha256':d.sha(path)}
def admission_time():
    assert datetime.now(timezone.utc) < datetime.fromisoformat('2026-10-04T02:00:00+00:00'), 'New training admission closed at10am Beijing'
def safe_extract(archive,out):
    out.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as z:
        for x in z.getmembers():
            assert x.isfile() and not x.name.startswith('/') and '..' not in Path(x.name).parts
            assert not x.issym() and not x.islnk()
        z.extractall(out)
def copy_dependency():
    SOURCE.mkdir(parents=True,exist_ok=True)
    target=SOURCE/'state_tools.py'
    data=(d.ROOT/'source/state_tools.py').read_bytes()
    if target.exists(): assert target.read_bytes()==data
    else: target.write_bytes(data)
    print(json.dumps({'state_tools':evidence(target),'status':'old_helpers_copied_bitexact_no_old_source_change'}))
def inventory():
    script='''from pathlib import Path
import json,subprocess,psutil
p=Path(BASE); totals={}
for f in p.rglob('*'):
 if f.is_file() and not f.is_symlink():
  rel=f.relative_to(p); k=rel.parts[0]; t=totals.setdefault(k,{'files':0,'bytes':0});t['files']+=1;t['bytes']+=f.stat().st_size
g=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True)
print(json.dumps({'path':str(p),'sections':totals,'GPU_aggregate':g.stdout.strip(),'CPU_aggregate':psutil.cpu_percent(.1),'freeRAM':psutil.virtual_memory().available}))
'''.replace('BASE',repr('/home/ubuntu/ai_gt_gpu_20261003'))
    raw=d.call(script)
    folder=ROOT/'observations';folder.mkdir(exist_ok=True)
    p=folder/(str(time.time_ns())+'_inventory.json');p.write_bytes(raw)
def stage():
    admission_time();copy_dependency()
    assert not (ROOT/'FREEZE.json').exists(),'Never refreeze'
    for name in ['MODEL_CHECKS.json','ENGINE_CHECKS.json','WORKER_SOURCE_REVIEW.json']:
        assert d.read(SOURCE/name)['pass'],name
    proposal=d.read(ROOT/'PROPOSAL.json')
    assert proposal['decision']=='SELECT_BILEVEL_GLOBAL_INTERACTION_TOPOLOGY_WITH_HARD_FRESH_RETRAIN'
    src={p.name:d.sha(p) for p in sorted(SOURCE.glob('*.py'))}
    assert {'nas_model.py','nas_engine.py','nas_worker.py','state_tools.py'} <= set(src)
    (ROOT/'packets').mkdir(exist_ok=True)
    fit=ROOT/'packets/FIT.pt';shutil.copyfile(d.ROOT/'private_raw_packets/FIT.pt',fit)
    config={'seed':742,'lr_W':.001,'lr_alpha':.0003,'batch_A':128,'batch_B':128,
            'clip_W':5.,'warmup_W_only':50,'max_updates':500,'wall_seconds':600}
    freeze={'schema':'bilevel_global_topology_search_v1','kind':'search','scope':'repeat_f0_inner',
        'created_utc':now(),'config':config,'checkpoints':[0,10,25,50,100,200,350,500],
        'source_sha256':src,'sources':[{'path':'source/'+n,'sha256':h} for n,h in src.items()],
        'packet_sha256':{'FIT.pt':d.sha(fit)},'packets':{'FIT':{'path':'packets/FIT.pt','sha256':d.sha(fit)}},
        'proposal_sha256':d.sha(ROOT/'PROPOSAL.json'),'policy_sha256':d.sha(ROOT/'DEADLINE_AND_REFLECTION.json'),
        'deadline_utc':'2026-10-04T03:00:00+00:00','no_query_features_in_search':True,
        'query_truth_uploaded':False,'test_uploaded':False,'automatic_continuation':False,
        'recipe_control':'L learned architecture versus U same computed architecture gradient discarded',
        'engineering_checks':{n:evidence(SOURCE/n) for n in ['MODEL_CHECKS.json','ENGINE_CHECKS.json']}}
    d.write(ROOT/'FREEZE.json',freeze)
    archive=ROOT/'private_payload.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for n in src:t.add(SOURCE/n,arcname='source/'+n)
        t.add(fit,arcname='packets/FIT.pt')
        for n in ['FREEZE.json','PROPOSAL.json','DEADLINE_AND_REFLECTION.json']:t.add(ROOT/n,arcname=n)
    d.call('from pathlib import Path\np=Path('+repr(REMOTE)+')\nassert not p.exists()\np.mkdir()\n')
    d.remote.upload(archive,REMOTE+'/payload.tar.gz')
    script='''from pathlib import Path
import tarfile,hashlib,json
p=Path(REMOTE);assert hashlib.sha256((p/'payload.tar.gz').read_bytes()).hexdigest()==HASH
with tarfile.open(p/'payload.tar.gz') as z:
 for x in z.getmembers():assert x.isfile() and not x.name.startswith('/') and '..' not in Path(x.name).parts
 z.extractall(p)
print(json.dumps({'remote':str(p),'payload_sha256':HASH,'sources_verified':True}))
'''.replace('REMOTE',repr(REMOTE)).replace('HASH',repr(d.sha(archive)))
    (ROOT/'STAGED.json').write_bytes(d.call(script))
def launch(mode,arm,manifest='FREEZE.json',decision=None,device='cuda'):
    assert arm in ('L','U') or mode in ('hardtrain','audit','gate')
    fpath=ROOT/manifest;freeze=d.read(fpath)
    run_id=freeze.get('run_id',arm)
    suffix='_'+device if mode=='gate' else ''
    receipt=ROOT/'launches'/f'{run_id}_{mode}{suffix}.json';receipt.parent.mkdir(exist_ok=True)
    assert not receipt.exists(),'Recorded launch is single-use'
    if mode in ('train','hardtrain'):
        admission_time()
        gatepath=ROOT/'remote_results/engineering/cuda'/arm/'GATE.json'
        gate=d.read(gatepath);assert gate['pass'] and gate['freeze_sha256']==d.sha(fpath)
        cpugate=ROOT/'remote_results/engineering/cpu'/arm/'GATE.json'
        assert d.read(cpugate)['pass'] and d.read(cpugate)['freeze_sha256']==d.sha(fpath)
        if mode=='train':
            alpha_gate=ROOT/'remote_results/engineering/cuda_alpha/L/GATE.json'
            ag=d.read(alpha_gate)
            assert ag['pass'] and ag['freeze_sha256']==d.sha(fpath)
        admission={'pass':True,'freeze_sha256':d.sha(fpath),'gate':evidence(gatepath),
             'CPU_gate':evidence(cpugate),
             'proposal_sha256':freeze['proposal_sha256'],'created_utc':now(),'action':'run finite frozen segment'}
        if mode=='train': admission['CUDA_alpha_state_gate']=evidence(alpha_gate)
        apath=ROOT/f'{run_id}_ADMISSION.json';assert not apath.exists();d.write(apath,admission)
        d.remote.upload(apath,REMOTE+'/'+apath.name)
    elif mode=='extract':
        assert decision
        apath=ROOT/f'{run_id}_EXTRACT_ADMISSION.json';assert not apath.exists()
        d.write(apath,{'pass':True,'freeze_sha256':d.sha(fpath),'decision_sha256':d.sha(ROOT/decision),'created_utc':now()})
        d.remote.upload(ROOT/decision,REMOTE+'/'+decision)
        d.remote.upload(apath,REMOTE+'/'+apath.name)
    else:apath=ROOT/f'{run_id}_ADMISSION.json'
    args=[d.PY,'-X','utf8','-B',REMOTE+'/source/nas_worker.py',mode,'--manifest',manifest,'--arm',arm,'--device',device]
    if mode in ('train','hardtrain','extract'):args+=['--admission',apath.name]
    if decision:args+=['--decision',decision]
    script='''from pathlib import Path
import subprocess,psutil,json,time
p=Path(REMOTE); rp=p/'launches'/NAME;rp.parent.mkdir(exist_ok=True);assert not rp.exists()
log=open(p/(NAME+'.log'),'wb'); c=subprocess.Popen(ARGS,cwd=p,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
v=psutil.Process(c.pid);r={'mode':MODE,'arm':ARM,'run_id':RUN,'pid':v.pid,'created':v.create_time(),'exe':v.exe(),'cmdline':v.cmdline(),'time':time.time()}
rp.write_text(json.dumps(r,indent=2));print(json.dumps(r))
'''.replace('REMOTE',repr(REMOTE)).replace('NAME',repr(receipt.name)).replace('ARGS',repr(args)).replace('MODE',repr(mode)).replace('ARM',repr(arm)).replace('RUN',repr(run_id))
    receipt.write_bytes(d.call(script))
def collect():
    folder=ROOT/'observations';folder.mkdir(exist_ok=True);serial=str(time.time_ns())
    mirror=ROOT/'remote_results'
    known={p.relative_to(mirror).as_posix():d.sha(p) for p in mirror.rglob('*') if p.is_file() and not p.is_symlink()}
    script='''from pathlib import Path
import json,psutil,subprocess,tarfile,hashlib,time
p=Path(REMOTE); states=[]
for f in (p/'launches').glob('*.json'):
 r=json.loads(f.read_text()); s={'mode':r['mode'],'arm':r['arm'],'run_id':r['run_id'],'pid':r['pid'],'same_identity_alive':False}
 try:
  v=psutil.Process(r['pid'])
  if abs(v.create_time()-r['created'])<.01:s['same_identity_alive']=v.exe()==r['exe'] and v.cmdline()==r['cmdline'] and v.status()!=psutil.STATUS_ZOMBIE
 except psutil.NoSuchProcess:pass
 states.append(s)
files=[]; skipped=0;known=KNOWN
with tarfile.open(p/'collected.tar.gz','w:gz') as z:
 for section in ['runs','engineering','launches','graphs','extraction','extraction_continued','continuation','continuation_source','research_actor/pt_stability']:
  for f in (p/section).rglob('*'):
   if f.is_file() and not f.is_symlink():
    rel=f.relative_to(p).as_posix()
    if known.get(rel)==hashlib.sha256(f.read_bytes()).hexdigest():skipped+=1;continue
    z.add(f,arcname=rel);files.append(rel)
 for f in p.glob('*.log'):
  if known.get(f.name)==hashlib.sha256(f.read_bytes()).hexdigest():skipped+=1;continue
  z.add(f,arcname=f.name)
g=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True)
print(json.dumps({'states':states,'GPU_aggregate':g.stdout.strip(),'CPU_aggregate':psutil.cpu_percent(.1),'freeRAM':psutil.virtual_memory().available,'files':files,'skipped_exact_local_files':skipped,'archive_sha256':hashlib.sha256((p/'collected.tar.gz').read_bytes()).hexdigest(),'time':time.time()}))
'''.replace('REMOTE',repr(REMOTE)).replace('KNOWN',repr(known))
    raw=d.call(script);snap=folder/(serial+'_snapshot.json');snap.write_bytes(raw)
    data=json.loads(raw.decode('utf-8'));target=folder/(serial+'_results.tar.gz')
    subprocess.run(['scp',*d.remote.SSH_OPTIONS,d.remote.HOST+':'+REMOTE+'/collected.tar.gz',str(target)],check=True)
    assert d.sha(target)==data['archive_sha256'],'Transfer exact'
    safe_extract(target,ROOT/'remote_results')
    d.write(ROOT/'LATEST.json',{'snapshot':evidence(snap),'results_archive':evidence(target),'states':data['states'],'time':data['time']})
    print(json.dumps({'retrieved_bytes':target.stat().st_size,'archive_exact':True,'snapshot':str(snap)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['copy_dependency','inventory','stage','gate','train','audit','extract','hardtrain','collect']);p.add_argument('--arm',default='L');p.add_argument('--manifest',default='FREEZE.json');p.add_argument('--decision');p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args()
    if a.mode in ('copy_dependency','inventory','stage','collect'):globals()[a.mode]()
    else:launch(a.mode,a.arm,a.manifest,a.decision,a.device)
