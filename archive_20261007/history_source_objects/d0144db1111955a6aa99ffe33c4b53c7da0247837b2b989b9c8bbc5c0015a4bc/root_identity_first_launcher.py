import os,sys,pathlib,json,time,psutil,runpy,hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='2'
root=pathlib.Path('/home/ubuntu/ai_gt_gpu_20261003/warm_adaptation_engineering_root_v1')
p=psutil.Process(os.getpid());argv=p.cmdline()
driver={'schema':'root_CUDA_engineering_actual_driver_v1','pid':p.pid,'create_time':p.create_time(),
 'executable':p.exe(),'argv':argv,'argv_sha256':hashlib.sha256(json.dumps(argv,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
 'actual_work_before_identity':0,'manifest_sha256':'37493b1bd07a9990912eedfe45ffaa2f100fbd7672d3e7b33be3ebb8c2175444','root_guard_sha256':'16061f4a32356b36224c40e8109772c8f174ce99602bd04d94233a2753107875',
 'scientific_updates_admitted':0,'engineering_updates_budget':42}
f=root/'ENGINEERING_DRIVER.json'
with f.open('x',encoding='utf8') as stream:json.dump(driver,stream,ensure_ascii=False,indent=2)
runner=root/'source_release_v2/runner/cuda_engineering_runner.py'
sys.path.insert(0,str(runner.parent))
sys.argv=[str(runner),'--manifest',str(root/'source_release_v2/metadata/FIT_ONLY_ENGINEERING_MANIFEST.json'),
 '--root-guard',str(root/'source_release_v2/metadata/ROOT_CUDA_ENGINEERING_AUTHORIZATION.json'),
 '--root-guard-sha256','16061f4a32356b36224c40e8109772c8f174ce99602bd04d94233a2753107875']
runpy.run_path(str(runner),run_name='__main__')
