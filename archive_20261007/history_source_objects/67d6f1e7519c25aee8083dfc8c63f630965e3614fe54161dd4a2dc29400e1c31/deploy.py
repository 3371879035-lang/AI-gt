"""One immutable first segment. Later segments require their own actor decision.

Only this task's pinned SSH transport and isolated remote directory are used.
No query labels, test packet, or other-project source is sent to the worker.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, subprocess, tarfile, time

ROOT = Path(__file__).resolve().parent.parent
REMOTE = '/home/ubuntu/ai_gt_gpu_20261003/staged_gam_20261004_v1'
PY = '/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
transport = ROOT.parents[1] / 'gpu_breakthrough_20261003/remote.py'
spec = importlib.util.spec_from_file_location('task_remote', transport)
remote = importlib.util.module_from_spec(spec); spec.loader.exec_module(remote)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, o): Path(p).write_text(json.dumps(o, ensure_ascii=False, indent=2), encoding='utf-8')
def call(s, timeout=120): return remote.run(PY+' -X utf8 -B -', s, timeout)

def stage():
    assert not (ROOT/'FREEZE.json').exists(), 'Immutable stage already recorded'
    proposal = read(ROOT/'actor/SOURCE_BACKED_PROPOSAL.json')
    p = proposal['first_segment']
    assert p['admitted_only']=='common main' and p['max_updates']==500
    assert read(ROOT/'source/TINY_CHECKS.json')['pass'] is True
    assert read(ROOT/'source/ENGINE_CHECKS.json')['pass'] is True
    sources = {x.name:sha(x) for x in sorted((ROOT/'source').glob('*.py'))}
    packets = {n:sha(ROOT/'private_raw_packets'/n) for n in ('FIT.pt','QUERY_FEATURES.pt')}
    config = {'phase':'main','arm':'M','seed':p['seed'],'lr':p['learning_rate'],
              'weight_decay':0.0,'batch_size':p['batch_size'],'clip_grad_norm':5.0,
              'max_updates':500,'wall_seconds':p['max_gpu_wall_seconds'],
              'optimizer':'Adam','clarity_lambda':0.1}
    freeze = {'schema':'staged_gam_first_segment_v1','scope':'repeat_f0_inner',
       'created_unix':time.time(),'config':config,'checkpoints':p['checkpoints'],
       'source_sha256':sources,'packet_sha256':packets,
       'sources':[{'path':'source/'+n,'sha256':h} for n,h in sources.items()],
       'packets':{'FIT':{'path':'private_raw_packets/FIT.pt','sha256':packets['FIT.pt']},
                  'query':{'path':'private_raw_packets/QUERY_FEATURES.pt','sha256':packets['QUERY_FEATURES.pt']}},
       'proposal_sha256':sha(ROOT/'actor/SOURCE_BACKED_PROPOSAL.json'),
       'homology_sha256':sha(ROOT/'history/HOMOLOGY.json'),
       'query_truth_uploaded':False,'test_uploaded':False,
       'scientific_authorization':'Only common-main 500 updates, not pair training or automatic continuation.',
       'selection':'All complete checkpoints exposed to local own-inner; independent actor must decide continuation or new structure.',
       'limits':['reused development fold','not full GAMI-Net','not full Dream-RSI/RRSI','no automatic data cleaning']}
    write(ROOT/'FREEZE.json',freeze)
    with tarfile.open(ROOT/'private_payload.tar.gz','w:gz') as z:
        for n in sources:z.add(ROOT/'source'/n,arcname='source/'+n)
        for n in packets:z.add(ROOT/'private_raw_packets'/n,arcname='packets/'+n)
        z.add(ROOT/'FREEZE.json',arcname='FREEZE.json')
    call('from pathlib import Path\np=Path('+repr(REMOTE)+')\nassert not p.exists(), "Do not overwrite remote phase"\np.mkdir(parents=True)\nprint("isolated_remote_created")\n')
    remote.upload(ROOT/'private_payload.tar.gz',REMOTE+'/payload.tar.gz')
    result=call('import tarfile,hashlib,json\nfrom pathlib import Path\np=Path('+repr(REMOTE)+')\nassert hashlib.sha256((p/"payload.tar.gz").read_bytes()).hexdigest()=='+repr(sha(ROOT/'private_payload.tar.gz'))+'\nwith tarfile.open(p/"payload.tar.gz") as t:\n for m in t.getmembers():\n  assert m.isfile() and not m.name.startswith("/") and ".." not in Path(m.name).parts\n t.extractall(p)\nprint(json.dumps({"remote":str(p),"payload_sha256":hashlib.sha256((p/"payload.tar.gz").read_bytes()).hexdigest()}))\n')
    (ROOT/'STAGED.json').write_bytes(result)

def launch(mode):
    receipt=ROOT/(mode.upper()+'_LAUNCH.json')
    assert not receipt.exists(),'Recorded finite launch cannot repeat'
    if mode=='train':
        g=read(ROOT/'remote_results/engineering/M/GATE.json');assert g['pass']
        adm={'pass':True,'freeze_sha256':sha(ROOT/'FREEZE.json'),
             'engineering_gate_sha256':sha(ROOT/'remote_results/engineering/M/GATE.json'),
             'decision':'execute only actor-proposed main first segment after actualCUDA restore gate',
             'time':time.time()}
        write(ROOT/'ADMISSION.json',adm);remote.upload(ROOT/'ADMISSION.json',REMOTE+'/ADMISSION.json')
    script='''import subprocess,json,time,psutil
from pathlib import Path
p=Path(REMOTE); mode=MODE
receipt=p/(mode+'_launch.json')
assert not receipt.exists(), 'Do not duplicate finite work'
log=open(p/(mode+'.log'),'wb')
child=subprocess.Popen([PY,'-X','utf8','-B',str(p/'source/worker.py'),mode,'--arm','M'],cwd=p,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
proc=psutil.Process(child.pid)
info={'mode':mode,'pid':proc.pid,'created':proc.create_time(),'exe':proc.exe(),'cmdline':proc.cmdline(),'time':time.time()}
receipt.write_text(json.dumps(info,indent=2)); print(json.dumps(info))
'''.replace('REMOTE',repr(REMOTE)).replace('MODE',repr(mode)).replace('PY',repr(PY))
    receipt.write_bytes(call(script))

def collect():
    script='''from pathlib import Path
import tarfile,json,psutil,subprocess
p=Path(REMOTE)
with tarfile.open(p/'results.tar.gz','w:gz') as t:
 for section in ['engineering','runs']:
  for f in (p/section).rglob('*'):
   if f.is_file():t.add(f,arcname=f.relative_to(p).as_posix())
 for f in p.glob('*.log'):t.add(f,arcname=f.name)
states=[]
for f in p.glob('*_launch.json'):
 r=json.loads(f.read_text()); state={'mode':r['mode'],'pid':r['pid'],'same_identity_alive':False}
 try:
  proc=psutil.Process(r['pid'])
  if abs(proc.create_time()-r['created'])<.01:
   state['same_identity_alive']=proc.exe()==r['exe'] and proc.cmdline()==r['cmdline'] and proc.status()!=psutil.STATUS_ZOMBIE
 except psutil.NoSuchProcess:pass
 states.append(state)
gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True)
print(json.dumps({'states':states,'GPU_aggregate':gpu.stdout.strip(),'CPU_aggregate':psutil.cpu_percent(.1),'freeRAM':psutil.virtual_memory().available,'files':[str(f.relative_to(p)) for f in p.rglob('*.json') if 'packets' not in str(f)]}))
'''.replace('REMOTE',repr(REMOTE))
    (ROOT/'LATEST_REMOTE_SNAPSHOT.json').write_bytes(call(script))
    subprocess.run(['scp',*remote.SSH_OPTIONS,remote.HOST+':'+REMOTE+'/results.tar.gz',str(ROOT/'results.tar.gz')],check=True)
    out=ROOT/'remote_results';out.mkdir(exist_ok=True)
    with tarfile.open(ROOT/'results.tar.gz') as t:
        for m in t.getmembers(): assert m.isfile() and '..' not in Path(m.name).parts and not m.name.startswith('/')
        t.extractall(out)

def assemble():
    report=read(ROOT/'remote_results/runs/M/COMPLETED.json')
    audit_path=ROOT/'remote_results/runs/M/AUDIT_COMPLETED.json';audit=read(audit_path)
    assert audit['pass']
    freeze=read(ROOT/'FREEZE.json')
    artifacts=[]
    def rec(path,role='artifact'):
        p=ROOT/path;r={'path':path,'sha256':sha(p),'role':role};artifacts.append(r);return {'path':path,'sha256':r['sha256']}
    frec=rec('FREEZE.json','freeze');arec=rec('remote_results/runs/M/AUDIT_COMPLETED.json','audit')
    for r in freeze['sources']:rec(r['path'],'source')
    evaluations=[]
    for row in report['evaluations']:
        item={'name':row['name'],'step':row['step']}
        for k in ('checkpoint','fit_eval','query_prediction'):
            path='remote_results/'+row[k]['path']
            assert sha(ROOT/path)==row[k]['sha256'];item[k]=rec(path,k)
        evaluations.append(item)
    for name in ('EVENTS.jsonl','COMPLETED.json'):
        rec('remote_results/runs/M/'+name)
    c={'schema':'raw_model_complete_v1','status':'COMPLETED','freeze':frec,'artifacts':artifacts,
       'saved_decoder_audit':arec,'evaluations':evaluations}
    assert not (ROOT/'COMPLETE_main.json').exists(),'No overwrite of completed science'
    write(ROOT/'COMPLETE_main.json',c)
    print(json.dumps({'evaluations':len(evaluations),'artifacts':len(artifacts),'status':'assembled_saved_decoder_audited'}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','gate','train','audit','collect','assemble']);a=p.parse_args()
    if a.mode=='stage':stage()
    elif a.mode=='collect':collect()
    elif a.mode=='assemble':assemble()
    else:launch(a.mode)
