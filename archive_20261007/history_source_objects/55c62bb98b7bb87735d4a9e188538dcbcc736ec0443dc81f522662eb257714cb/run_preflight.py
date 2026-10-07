"""Finish pre-freeze hash-bound CUDA engineering checks, preserving all receipts."""
import json
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from remote import run, upload, SSH_OPTIONS, HOST
sys.path.insert(0,str(ROOT/'source'))
from engine import write, sha
RROOT='/home/ubuntu/ai_gt_gpu_20261003/study_energy_v2'
PY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'

def download(src,dst):
    subprocess.run(['scp',*SSH_OPTIONS,HOST+':'+src,str(dst)],check=True,capture_output=True,timeout=90)

def main():
    if (ROOT/'FREEZE.json').exists():raise RuntimeError('Already frozen; no preflight source mutation')
    names=['contracts.py','engine.py','model.py','primitive.py','worker.py']
    for n in names:upload(ROOT/'source'/n,RROOT+'/source/'+n)
    upload(ROOT/'throughput.py',RROOT+'/throughput.py')
    manifest={n:sha(ROOT/'source'/n) for n in names}
    run('python3 -',f'''import pathlib,hashlib,json
root=pathlib.Path({RROOT!r})
assert {{n:hashlib.sha256((root/'source'/n).read_bytes()).hexdigest() for n in {names!r}}}=={manifest!r}
print(json.dumps(dict(source_verified=True)))
''')
    download(RROOT+'/MODEL_GATE_cuda.json',ROOT/'MODEL_GATE_cuda.json')
    mh=sha(ROOT/'MODEL_GATE_cuda.json')
    p=' '.join('--packet '+RROOT+'/input_packets/repeat_f'+str(i)+'_inner.pt' for i in range(3))
    cmd=f'CUBLAS_WORKSPACE_CONFIG=:4096:8 {PY} -B {RROOT}/source/contracts.py {p} --output {RROOT}/contracts_attempt2 --device cuda --math-gate {RROOT}/MODEL_GATE_cuda.json --math-gate-sha256 {mh} --seed-base 263003 --threads 2 --bench-updates 8'
    run(cmd,timeout=300)
    download(RROOT+'/contracts_attempt2/CONTRACTS.json',ROOT/'CONTRACTS_CUDA.json')
    upload(ROOT/'CONTRACTS_CUDA.json',RROOT+'/CONTRACTS_CUDA.json')
    assert json.loads((ROOT/'CONTRACTS_CUDA.json').read_text())['passed']
    packets=' '.join(RROOT+'/input_packets/repeat_f'+str(i)+'_inner.pt' for i in range(3))
    run(f'CUBLAS_WORKSPACE_CONFIG=:4096:8 {PY} -B {RROOT}/throughput.py --packets {packets} --output {RROOT}/throughput --levels 1 3 6 8 --updates 32',timeout=600)
    download(RROOT+'/throughput/THROUGHPUT.json',ROOT/'THROUGHPUT.json')
    write(ROOT/'PREFLIGHT_COMPLETED.json',dict(passed=True,source_hashes=manifest,
        math_gate_sha256=mh,contracts_sha256=sha(ROOT/'CONTRACTS_CUDA.json'),
        throughput_sha256=sha(ROOT/'THROUGHPUT.json'),candidate_training_started=False))

if __name__=='__main__':main()
