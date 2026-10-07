"""Pin actual inspected versions and the reviewed worker's explicit runtime flags."""
from pathlib import Path
import json,hashlib
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=HERE/'ACTUAL_REMOTE_ENVIRONMENT.json'
assert sha(source)=='374b979cb6a3d70652f5daf3b211795d441486d96aaf4083a4096344db818816'
actual=json.loads(source.read_text(encoding='utf-8'))['actual']['runtime_expectations']
assert actual['python_executable']=='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
contract=dict(schema='feature_stage_environment_v1',runtime=dict(
 python=actual['python_version'],torch=actual['torch_version'],numpy=actual['numpy_version'],
 torch_cuda_runtime=actual['cuda_runtime'],platform='linux',threads=2,interop_threads=1,
 deterministic_algorithms=True))
out=HERE/'ENVIRONMENT_CONTRACT.json'
assert not out.exists()
out.write_text(json.dumps(contract,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
receipt=dict(schema='feature_actual_versions_environment_contract_v1',actual_observation=dict(path=str(source),sha256=sha(source)),
 environment_contract=dict(path=str(out),sha256=sha(out)),
 runtime_note='Versions are actual task venv observations. Production interop1 is an explicit worker configuration, whereas the read-only resource snapshot used interop2. The actual CUDA engineering and worker runtime will verify the production configuration.',
 actual_cuda_engineering_verified=False,scientific_updates=0,source_sha256=sha(__file__))
p=HERE/'ENVIRONMENT_CONTRACT_PROVENANCE.json';assert not p.exists()
p.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps(dict(environment_contract=receipt['environment_contract'],provenance=dict(path=str(p),sha256=sha(p))),ensure_ascii=False))
