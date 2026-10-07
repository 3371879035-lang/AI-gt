"""Task-specific finite deployment. Never relaunch a recorded finite operation."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,subprocess,tarfile,shlex,time
ROOT=Path(__file__).resolve().parent
REMOTE='/home/ubuntu/ai_gt_gpu_20261003/cross_concept_20261004_v1'
PY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
spec=importlib.util.spec_from_file_location('task_remote',ROOT.parents[1]/'gpu_breakthrough_20261003/remote.py');remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def call(script,timeout=60):return remote.run(PY+' -',script,timeout)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['stage','gate','train','audit','collect']);a=ap.parse_args()
    if a.mode=='stage':
        assert not (ROOT/'CONTRACT.json').exists(),'No refreeze/overwrite'
        c={'schema':'cross_project_concept_probe_v1','scope':'repeat_f0_inner','arms':['P','C','J'],
           'scientific_complete_points':[0,500],'initial_updates_per_arm':500,'seed':741,'continuation_default':'none',
           'risk_lambda':1,'AdamW_lr':.001,'weight_decay':.0001,'batch_size':128,'gradient_clip':5,
           'source_sha256':{p.name:sha(p) for p in (ROOT/'source').glob('*.py')},
           'packet_sha256':{n:sha(ROOT/'private_packets'/n) for n in ['FIT.pt','QUERY_FEATURES.pt']},
           'query_truth_uploaded':False,'test_packet_uploaded':False,'geometry_supervised_sameFIT_not_OOF':True,
           'prior_proposal':{'path':str(ROOT.parent/'cloud/PROPOSED_GPU_CONCEPT_STUDY.json'),'sha256':sha(ROOT.parent/'cloud/PROPOSED_GPU_CONCEPT_STUDY.json')},
           'primary':'https://arxiv.org/html/1806.07538v2','primary_scope':'concept-space adaptation, not full SENN paper or score guarantee',
           'sameFIT_strong_control_status':'fullV16 orderedFIT/query cache located; audit receipt and local scorer gate required',
           'source_fixed_before_new_inner_scores':True}
        (ROOT/'CONTRACT.json').write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf-8')
        with tarfile.open(ROOT/'private_payload.tar.gz','w:gz') as z:
            for n in c['source_sha256']:z.add(ROOT/'source'/n,arcname='source/'+n)
            for n in c['packet_sha256']:z.add(ROOT/'private_packets'/n,arcname='packets/'+n)
            z.add(ROOT/'CONTRACT.json',arcname='CONTRACT.json')
        call('from pathlib import Path\np=Path('+repr(REMOTE)+')\nassert not p.exists(), "Remote destination exists"\np.mkdir(parents=True)\nprint("isolated_destination_created")\n')
        remote.upload(ROOT/'private_payload.tar.gz',REMOTE+'/payload.tar.gz')
        result=call('import tarfile,hashlib,json\nfrom pathlib import Path\np=Path('+repr(REMOTE)+')\nassert hashlib.sha256((p/"payload.tar.gz").read_bytes()).hexdigest()=='+repr(sha(ROOT/'private_payload.tar.gz'))+'\nwith tarfile.open(p/"payload.tar.gz") as t:\n for m in t.getmembers():\n  assert m.isfile() and not m.name.startswith("/") and ".." not in Path(m.name).parts\n t.extractall(p)\nprint(json.dumps({"remote":str(p),"payload_sha256":hashlib.sha256((p/"payload.tar.gz").read_bytes()).hexdigest()}))\n')
        (ROOT/'STAGED.json').write_bytes(result)
    elif a.mode in ('gate','train','audit'):
        receipt=ROOT/(a.mode.upper()+'_LAUNCH.json');assert not receipt.exists(),'Recorded launch cannot repeat'
        if a.mode=='train':
            g=[json.loads((ROOT/'remote_results/engineering'/arm/'GATE.json').read_text()) for arm in 'PCJ']
            assert all(x['pass'] for x in g) and len(set(x['initial_model_digest'] for x in g))==1
            adm={'contract_sha256':sha(ROOT/'CONTRACT.json'),'decision':'admit3x500 after actualCUDA engineering restore gates; no automatic continuation','time':time.time()}
            (ROOT/'ADMISSION.json').write_text(json.dumps(adm,indent=2));remote.upload(ROOT/'ADMISSION.json',REMOTE+'/ADMISSION.json')
        script='''import subprocess,json,time,psutil
from pathlib import Path
p=Path(REMOTE)
mode=MODE
receipt=p/(mode+"_launch.json")
assert not receipt.exists(),"Do not duplicate finite operation"
jobs=[]
for arm in "PCJ":
    log=open(p/(mode+"_"+arm+".log"),"wb")
    child=subprocess.Popen([PY,"-X","utf8","-B",str(p/"source/probe_worker.py"),mode,"--arm",arm],cwd=p,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    proc=psutil.Process(child.pid)
    jobs.append({"arm":arm,"pid":proc.pid,"created":proc.create_time(),"exe":proc.exe(),"cmdline":proc.cmdline()})
result={"mode":mode,"jobs":jobs,"time":time.time()}
receipt.write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''.replace('REMOTE',repr(REMOTE)).replace('MODE',repr(a.mode)).replace('PY',repr(PY))
        receipt.write_bytes(call(script))
    else:
        output=call('''from pathlib import Path
import tarfile,json,psutil,subprocess
p=Path(REMOTE)
with tarfile.open(p/"results.tar.gz","w:gz") as t:
 for section in ["engineering","runs"]:
  if (p/section).exists():
   for f in (p/section).rglob("*"):
    if f.is_file():t.add(f,arcname=str(f.relative_to(p)))
 for f in p.glob("*.log"):t.add(f,arcname=f.name)
states=[]
for section in ["engineering","runs"]:
 for arm in "PCJ":
  q=p/section/arm
  states.append({"section":section,"arm":arm,"files":[f.name for f in q.glob("*") if f.suffix==".json"]})
gpu=subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,memory.total,power.draw","--format=csv,noheader,nounits"],capture_output=True,text=True)
print(json.dumps({"states":states,"gpu":gpu.stdout.strip(),"CPU_aggregate":psutil.cpu_percent(.1),"freeRAM":psutil.virtual_memory().available}))
'''.replace('REMOTE',repr(REMOTE)))
        (ROOT/'LATEST_REMOTE_SNAPSHOT.json').write_bytes(output)
        subprocess.run(['scp',*remote.SSH_OPTIONS,remote.HOST+':'+REMOTE+'/results.tar.gz',str(ROOT/'results.tar.gz')],check=True)
        out=ROOT/'remote_results';out.mkdir(exist_ok=True)
        with tarfile.open(ROOT/'results.tar.gz') as t:
            for m in t.getmembers():assert m.isfile() and '..' not in Path(m.name).parts and not m.name.startswith('/')
            t.extractall(out)
if __name__=='__main__':main()
