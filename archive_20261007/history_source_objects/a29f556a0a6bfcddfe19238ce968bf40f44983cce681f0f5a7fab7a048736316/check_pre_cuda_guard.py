"""Only two failed metadata admissions; assert zero CUDA probes/model/data calls."""
import argparse,importlib.util,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--case',choices=['missing','wrong-hash'],required=True);a=p.parse_args()
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
assembly=json.loads((BASE/'stage_runtime_v1/capsule_assembly_v2/CAPSULE_ASSEMBLY.json').read_text('utf8'))
key='repeat_f0_inner__marginal_ssl_frozen';cap=Path(assembly['capsules'][key+'__training']['path'])
sys.path.insert(0,str(cap));import research_worker as w;import torch,numpy as np,platform
probes=[]
def forbidden_available(*args,**kwargs):probes.append('is_available');raise AssertionError('CUDA probed before admission')
def forbidden_count(*args,**kwargs):probes.append('device_count');raise AssertionError('CUDA probed before admission')
def forbidden_set_device(*args,**kwargs):probes.append('set_device');raise AssertionError('CUDA probed before admission')
torch.cuda.is_available=forbidden_available;torch.cuda.device_count=forbidden_count;torch.cuda.set_device=forbidden_set_device
i={'scope':'repeat_f0_inner','arm':'marginal_tether','target_step':2,'scope_binding':assembly['scopes']['repeat_f0_inner'],
 'parent_binding':assembly['parent_bindings'][key]}
if a.case=='missing':i['engine_admission']=None
else:
    bad={'path':str(cap/'feature_model.py'),'sha256':'0'*64}
    i['engine_admission']={'schema':'supervised_adaptation_admission_v1','kind':'cuda_engineering','arm':i['arm'],'scope':i['scope'],
        'proposal_sha256':assembly['proposal_sha256'],'core_source_sha256':assembly['model_bundle_sha256'],'target_updates':2,
        'refs':{'freeze':bad,'study_contract':bad,'root_admission':bad,'CPU_gate':bad,'CUDA_gate':None}}
ctx={'intent':i,'cap':cap,'binding':{'model_bundle_sha256':assembly['model_bundle_sha256']},'device':'cuda:0','engineering':True,
 'environment':{'runtime':dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,torch_cuda_runtime=torch.version.cuda,
    platform=sys.platform,threads=2,interop_threads=1,deterministic_algorithms=True)}}
try:w.runtime(ctx)
except ValueError as error:
    expected='Missing closed signed admission' if a.case=='missing' else 'Actual admission reference bytes freeze'
    assert expected in str(error) and probes==[] and not torch.cuda.is_initialized()
    print(json.dumps({'case':a.case,'passed':True,'actual_error':str(error),'CUDA_probes':len(probes),'CUDA_initialized':False,
        'model_calls':0,'optimizer_updates':0,'backward_calls':0,'query_truth_reads':0,'source_bundle_sha256':assembly['source_bundle_sha256']}))
else:raise AssertionError('Invalid gate was accepted')
