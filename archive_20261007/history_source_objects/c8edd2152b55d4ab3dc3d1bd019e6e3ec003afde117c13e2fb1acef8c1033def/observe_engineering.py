"""One short own-PID/own-artifact observation, optional one-time saved replay."""
import argparse
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
TASK=HERE.parent.parents[2]/'gpu_breakthrough_20261003'/'remote.py'
def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',required=True);p.add_argument('--launch-replays',action='store_true');args=p.parse_args()
    launch_path=Path(args.launch).resolve();launch=json.loads(launch_path.read_text(encoding='utf-8'))
    spec=importlib.util.spec_from_file_location('own_remote',TASK);remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
    payload=dict(launch=launch,launch_replays=args.launch_replays)
    script='''import hashlib,json,subprocess,os,psutil,time
from pathlib import Path
p=PAYLOAD;launch=p['launch'];root=Path(launch['remote_root'])
sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
def identity_status(i):
    try:
        q=psutil.Process(i['pid'])
        if q.create_time()!=i['create_time']:return dict(alive=False,status='recorded_PID_reused')
        if q.exe()!=i['exe']:return dict(alive=False,status='recorded_exe_mismatch')
        if q.cmdline()!=i['cmdline']:return dict(alive=False,status='recorded_cmdline_mismatch')
        return dict(alive=q.is_running() and q.status()!=psutil.STATUS_ZOMBIE,status='own_identity_exact')
    except psutil.NoSuchProcess:return dict(alive=False,status='confirmed_absent')
def artifact(path):
    q=Path(path)
    return dict(path=str(q),sha256=sha(q),value=json.loads(q.read_text())) if q.is_file() else None
rows=[]
for row in launch['managed']:
    mode=row['mode'];output=Path(row['output']);result=artifact(output/'RESULT.json');failed=artifact(output/'FAILED.json')
    replay_meta=root/('replay_launch_'+mode+'.json');replay_output=root/('REPLAY_'+mode+'.json')
    if p['launch_replays'] and result is not None and failed is None and not replay_meta.exists():
        assert result['value']['passed'] is True and result['value']['authority_sha256']==launch['authority_sha256']
        assert result['value']['scientific_updates']==0
        argv=row['argv'].copy();argv[argv.index('--mode')+1]='replay';argv[argv.index('--output')+1]=str(replay_output)
        argv+=['--receipt',result['path'],'--receipt-sha',result['sha256']]
        claim=root/('replay_claim_'+mode+'.json')
        with claim.open('x') as f:json.dump(dict(argv=argv,worker_receipt=result['sha256']),f)
        log=open(root/('replay_'+mode+'.log'),'xb')
        child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,shell=False,
            env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8'))
        own=psutil.Process(child.pid);identity=dict(pid=child.pid,create_time=own.create_time(),exe=own.exe(),cmdline=own.cmdline())
        with replay_meta.open('x') as f:json.dump(dict(identity=identity,argv=argv),f)
    replay=artifact(replay_output)
    replay_identity=json.loads(replay_meta.read_text())['identity'] if replay_meta.exists() else None
    log=Path(row['log']);replay_log=root/('replay_'+mode+'.log')
    rows.append(dict(mode=mode,status=identity_status(row['identity']),result=result,failed=failed,
        execution_log_tail=log.read_text(errors='replace')[-4500:] if log.exists() else None,replay=replay,
        replay_status=identity_status(replay_identity) if replay_identity else None,
        replay_log_tail=replay_log.read_text(errors='replace')[-4500:] if replay_log.exists() else None))
gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits','-i','0'],capture_output=True,text=True,shell=False)
v=psutil.virtual_memory()
print(json.dumps(dict(schema='root_feature_CUDA_engineering_short_observation_v1',at_UTC=time.time(),remote_root=str(root),
    GPU_aggregate=gpu.stdout.strip(),CPU_aggregate=psutil.cpu_percent(interval=.2),free_RAM_bytes=v.available,managed=rows)))
'''.replace('PAYLOAD',repr(payload))
    raw=remote.run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script=script,timeout=30)
    value=json.loads(raw.decode('utf-8'));name='OBSERVATION_'+str(value['at_UTC']).replace('.','_')+'.json'
    with (launch_path.parent/name).open('x',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(local_snapshot=str(launch_path.parent/name),all_results=all(r['result'] for r in value['managed']),
        all_replays=all(r['replay'] for r in value['managed']),GPU=value['GPU_aggregate']),ensure_ascii=False))
if __name__=='__main__':main()
