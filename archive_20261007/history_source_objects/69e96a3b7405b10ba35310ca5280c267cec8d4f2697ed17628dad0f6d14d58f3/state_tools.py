"""Existing complete-state/RNG helpers copied unchanged; no legacy contract import."""
import copy, hashlib, os, random
import numpy as np
import torch
def require(v,m):
    if not v: raise ValueError(m)

def cpu_tree(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list): return [cpu_tree(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)

def digest(value):
    h = hashlib.sha256()
    def visit(v):
        if isinstance(v, torch.Tensor):
            a=v.detach().cpu().contiguous().numpy()
            h.update(b'T'+str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes())
        elif isinstance(v, dict):
            h.update(b'D')
            for k in sorted(v): visit(k);visit(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(b'L' if isinstance(v,list) else b'U')
            for x in v:visit(x)
            h.update(b'E')
        else:h.update((type(v).__name__+':'+repr(v)+';').encode('utf-8'))
    visit(value);return h.hexdigest()

def rng_state():
    n=np.random.get_state()
    return dict(python=random.getstate(),numpy=dict(name=n[0],keys=torch.from_numpy(n[1].astype(np.int64)),
        pos=n[2],has_gauss=n[3],cached=n[4]),torch_CPU=torch.get_rng_state().clone(),
        torch_CUDA=[v.cpu().clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else [])

def restore_rng(rng, device):
    require(set(rng)=={'python','numpy','torch_CPU','torch_CUDA'},'Every RNG exact fields')
    random.setstate(rng['python']);n=rng['numpy']
    np.random.set_state((n['name'],n['keys'].numpy().astype(np.uint32),n['pos'],n['has_gauss'],n['cached']))
    torch.set_rng_state(rng['torch_CPU'])
    if device.type=='cuda':
        require(torch.cuda.is_initialized() and len(rng['torch_CUDA'])==torch.cuda.device_count(),'Every CUDA RNG restore')
        torch.cuda.set_rng_state_all(rng['torch_CUDA'])
    else:require(not rng['torch_CUDA'],'CPU restore cannot silently drop CUDA state')

def runtime_identity(device):
    return dict(torch=str(torch.__version__),numpy=str(np.__version__),cuda=torch.version.cuda,
        device_type=device.type,device_index=device.index,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))

def grad_group_norm(parameters):
    return float(sum(float(p.grad.detach().double().square().sum()) for p in parameters if p.grad is not None)**.5)
