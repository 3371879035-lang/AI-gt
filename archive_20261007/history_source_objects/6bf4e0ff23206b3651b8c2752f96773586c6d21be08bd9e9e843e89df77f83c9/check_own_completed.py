from pathlib import Path
import json,importlib.util
ROOT=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('own_remote',ROOT.parents[1]/'gpu_breakthrough_20261003/remote.py')
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)
records=[json.loads(p.read_text()) for p in (ROOT/'gradients_DRIVER.json',ROOT/'deleted_DRIVER.json',ROOT/'projection/DRIVER.json')]
code='''import psutil,json,subprocess,time
records=RECORDS
out=[]
for a in records:
 try:
  p=psutil.Process(a['pid']);created=p.create_time()
  if abs(created-a['created'])>0.01:
   out.append({'pid':a['pid'],'recorded_instance_alive':False,'pid_reused':True});continue
  out.append({'pid':a['pid'],'recorded_instance_alive':True,'exe_equal':p.exe()==a['exe'],'cmdline_equal':p.cmdline()==a['cmdline']})
 except psutil.NoSuchProcess:out.append({'pid':a['pid'],'recorded_instance_alive':False})
g=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True)
print(json.dumps({'own_diagnostics':out,'GPU_aggregate':g.stdout.strip(),'time':time.time()}))
'''.replace('RECORDS',repr(records))
raw=r.run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -',code,30)
(ROOT/'FINAL_OWN_PROCESS_CHECK.json').write_bytes(raw)
