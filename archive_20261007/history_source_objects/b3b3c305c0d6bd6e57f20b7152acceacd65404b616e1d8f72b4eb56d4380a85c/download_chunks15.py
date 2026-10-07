from pathlib import Path
import subprocess, concurrent.futures, os, sys
base=Path(r"D:\AI+钢铁4\gpu_chunks"); base.mkdir(parents=True,exist_ok=True)
opts=['-o','BatchMode=yes','-o','ConnectTimeout=15','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=C:/Users/huani/.ssh/known_hosts_ai_gt_ucloud_20261003','-i','C:/Users/huani/.ssh/id_ed25519_ai_gt_ucloud_20261003']
chunks=[f'gpu_full_chunk_{i:03d}' for i in range(15)]
def one(name):
 out=base/name
 if out.exists() and out.stat().st_size>0: return name,'exists',out.stat().st_size
 cmd=['scp',*opts,f'ubuntu@117.50.220.91:/home/ubuntu/{name}',str(out)]
 r=subprocess.run(cmd,capture_output=True,text=True)
 if r.returncode: raise RuntimeError(name+' '+r.stderr[-500:])
 return name,'ok',out.stat().st_size
with concurrent.futures.ThreadPoolExecutor(max_workers=15) as ex:
 for f in concurrent.futures.as_completed([ex.submit(one,n) for n in chunks]): print(f.result(),flush=True)
print('DONE')
