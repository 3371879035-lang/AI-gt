"""Complete-state helpers for the operator-learning runtime."""
from __future__ import annotations
import copy, hashlib, os, random
import numpy as np
import torch

def require(value, message):
    if not value:
        raise ValueError(message)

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
            a = v.detach().cpu().contiguous().numpy()
            h.update(b'T' + str(a.dtype).encode() + repr(a.shape).encode() + a.tobytes())
        elif isinstance(v, dict):
            h.update(b'D')
            for k in sorted(v): visit(k); visit(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(b'L' if isinstance(v, list) else b'U')
            for x in v: visit(x)
            h.update(b'E')
        else:
            h.update((type(v).__name__ + ':' + repr(v) + ';').encode('utf-8'))
    visit(value)
    return h.hexdigest()

def rng_state():
    n = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': {'name': n[0], 'keys': torch.from_numpy(n[1].astype(np.int64)),
                  'pos': n[2], 'has_gauss': n[3], 'cached': n[4]},
        'torch_CPU': torch.get_rng_state().clone(),
        'torch_CUDA': [v.cpu().clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else [],
    }

def restore_rng(state, device):
    require(set(state) == {'python', 'numpy', 'torch_CPU', 'torch_CUDA'}, 'Complete RNG state')
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n['name'], n['keys'].numpy().astype(np.uint32), n['pos'], n['has_gauss'], n['cached']))
    torch.set_rng_state(state['torch_CPU'])
    if device.type == 'cuda':
        require(torch.cuda.is_initialized(), 'CUDA must be initialized for CUDA restore')
        require(len(state['torch_CUDA']) == torch.cuda.device_count(), 'All CUDA RNG streams required')
        torch.cuda.set_rng_state_all(state['torch_CUDA'])
    else:
        require(not state['torch_CUDA'], 'CPU restore cannot discard CUDA RNG')

def runtime_identity(device):
    return {'torch': str(torch.__version__), 'numpy': str(np.__version__),
            'cuda': torch.version.cuda, 'device_type': device.type,
            'device_index': device.index,
            'deterministic': torch.are_deterministic_algorithms_enabled(),
            'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}

def grad_norm(parameters):
    return float(sum(float(p.grad.detach().double().square().sum())
                     for p in parameters if p.grad is not None) ** 0.5)
