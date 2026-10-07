"""Read actual task venv and aggregate resources; no data/model/update/process list."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import sys,json,platform,subprocess,importlib.metadata,time
import numpy,torch,psutil
torch.set_num_threads(2)
torch.set_num_interop_threads(2)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
runtime=dict(python_version=platform.python_version(),python_executable=sys.executable,
 torch_version=torch.__version__,numpy_version=numpy.__version__,psutil_version=psutil.__version__,
 cuda_runtime=torch.version.cuda,device_name=torch.cuda.get_device_name(0),
 threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
 deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
 tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
 cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,
 CUBLAS_WORKSPACE_CONFIG=os.environ['CUBLAS_WORKSPACE_CONFIG'],
 utf8_mode=bool(sys.flags.utf8_mode),dont_write_bytecode=bool(sys.flags.dont_write_bytecode))
command=['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit','--format=csv,noheader,nounits']
gpu=subprocess.run(command,check=True,capture_output=True,text=True)
ram=psutil.virtual_memory()
print(json.dumps(dict(schema='feature_actual_remote_environment_readonly_v1',runtime_expectations=runtime,
 aggregate_resources=dict(gpu_query_fields=command[1],gpu_csv=gpu.stdout.strip(),
 cpu_percent=psutil.cpu_percent(interval=1),logical_cpu_count=psutil.cpu_count(),
 ram_total_bytes=ram.total,ram_available_bytes=ram.available,ram_percent=ram.percent),
 model_constructed=False,optimizer_updates=0,backward_calls=0,
 training_data_read=False,query_truth_read=False,process_list_read=False),ensure_ascii=False,allow_nan=False))
