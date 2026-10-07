"""SOURCE ONLY: spawn-isolated member JVP/VJP, no data/model path readers.

Canonical 32-direction calculation and parent reduction preserve D1 semantics.
Actual dynamic expert classes need a separately reviewed explicit serialization
adapter; this module fails closed instead of reloading a checkpoint implicitly.
"""
import concurrent.futures as cf
import ctypes
import hashlib
import multiprocessing as mp
import os
import pickle

import torch
from torch.func import functional_call, jvp

GIB = 1024 ** 3
RESERVE = 5 * GIB
WORKER_BUDGET = 640 * 1024 ** 2


def process_memory():
    """Current-process working set and private bytes; never touch other PIDs."""
    if os.name != 'nt': return {'available':False}
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ('peak_working','working','peak_pool','pool','peak_nonpaged','nonpaged','pagefile','peak_pagefile','private')]
    value=Counters();value.cb=ctypes.sizeof(value)
    kernel=ctypes.windll.kernel32; kernel.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    if not ctypes.windll.psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(value),value.cb):raise OSError('private memory query')
    return dict(working_set_bytes=value.working,peak_working_set_bytes=value.peak_working,private_bytes=value.private)


def worker_memory():
    return dict(cold_after_import=cold_memory,after_geometry=process_memory())


def free_memory():
    if os.name == 'nt':
        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                        ('total', ctypes.c_ulonglong), ('available', ctypes.c_ulonglong),
                        ('page_total', ctypes.c_ulonglong), ('page_available', ctypes.c_ulonglong),
                        ('virtual_total', ctypes.c_ulonglong), ('virtual_available', ctypes.c_ulonglong),
                        ('extended_available', ctypes.c_ulonglong)]
        state = Status(); state.length = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise OSError('memory query failed')
        return state.available
    with open('/proc/meminfo') as stream:
        return int(next(line.split()[1] for line in stream if line.startswith('MemAvailable:'))) * 1024


def admit(requested, reserve=RESERVE, per_worker=WORKER_BUDGET):
    if type(requested) is not int or requested < 1 or reserve < RESERVE or per_worker < WORKER_BUDGET:
        raise ValueError('explicit conservative resource budget')
    count = min(requested, max(0, (free_memory() - reserve) // per_worker), os.cpu_count() or 1)
    if count < 1:
        raise RuntimeError('DEFER: insufficient RAM for one worker with >=5GiB reserve')
    return int(count)


def worker_init(snapshot, digest):
    # Environment is established before spawn/import by pool.__enter__.
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    import importlib.util
    with open(snapshot, 'rb') as stream:
        source = stream.read()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError('immutable geometry source hash mismatch')
    spec = importlib.util.spec_from_file_location('_parallel_immutable_geometry', snapshot)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    global direction
    direction = module.direction
    global cold_memory
    cold_memory=process_memory()


def member_job(blob):
    p = pickle.loads(blob)
    return member_compute(p)


def member_compute(p):
    allowed = {'branch','ordinal','expert','frozen','buffers','body','transform','X','coefficient','normalization','anchor_weights','design_weights'}
    if set(p) != allowed:
        raise ValueError('geometry-only payload keys; labels are forbidden')
    expert = p['expert'].eval()
    body = {n: t.detach().clone().requires_grad_(True) for n,t in p['body'].items()}
    parameters = {**p['frozen'], **body}
    inputs = p['X'] if p['transform'] is None else p['transform'](p['X'])
    head = {n: t for n,t in parameters.items() if n.startswith('median_head.')}
    def physical(h):
        out = functional_call(expert, ({**parameters, **h}, p['buffers']), (inputs,), strict=True)
        if out.ndim == 3: out = out[:,:,1]
        if out.ndim != 2 or out.shape[1] != 1: raise ValueError('Time-only median output')
        return out[:,0]
    value = physical(head).to(torch.float64)
    raw = torch.stack([jvp(physical, (head,), ({n: direction(p['ordinal'], n, t, d) for n,t in head.items()},))[1] for d in range(32)], 1).to(torch.float64)
    if p['anchor_weights'] is None:
        return value.detach(), raw.detach(), None, torch.get_num_threads()
    norm = p['normalization']; b = p['branch']; c = p['coefficient'].to(torch.float64)
    scalar = (p['anchor_weights'] * c * value / 3).sum() + (p['design_weights'][:,b] * norm['mean_time'] * c * raw / norm['rms'][b] / 3).sum()
    grads = torch.autograd.grad(scalar, list(body.values()), allow_unused=True)
    output = {f"{b}/{p['ordinal']}/{n}": (torch.zeros_like(body[n]) if g is None else g.detach()) for n,g in zip(body, grads)}
    return None, None, output, torch.get_num_threads()


class ParallelGeometry:
    def __init__(self, view, snapshot, digest, workers=2):
        self.view = view; self.snapshot = snapshot; self.digest = digest; self.requested = workers
        self.pool = None; self.worker_threads = []

    def __enter__(self):
        self.workers = admit(self.requested)
        # Child interpreters see one-thread native libraries before torch import.
        keys = ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE')
        self.previous_env = {k:os.environ.get(k) for k in keys}
        for k in keys: os.environ[k] = '1'
        self.pool = cf.ProcessPoolExecutor(self.workers, mp_context=mp.get_context('spawn'), initializer=worker_init, initargs=(self.snapshot, self.digest))
        return self

    def __exit__(self, *args):
        if self.pool is not None: self.pool.shutdown(wait=True, cancel_futures=True)
        for k,v in self.previous_env.items():
            if v is None: os.environ.pop(k,None)
            else: os.environ[k] = v

    def _jobs(self, theta, X, wa=None, wd=None):
        self.active=[]
        try:return self._jobs_unchecked(theta,X,wa,wd)
        except BaseException:
            for future in self.active:future.cancel()
            # Fail closed; context exit drains only this pool's running jobs.
            raise

    def _jobs_unchecked(self, theta, X, wa=None, wd=None):
        if self.pool is None: raise RuntimeError('explicit pool context required')
        if set(theta) != set(self.view.body_keys): raise ValueError('mutable BODY whitelist')
        if X.device.type != 'cpu': raise ValueError('CPU only')
        # Serialize exactly one member and explicit theta snapshot. Never send
        # whole view, fixed baseline callable, original checkpoint, or targets.
        def payload(b,o):
            frozen = self.view.frozen[b][o]
            p = dict(branch=b,ordinal=o,expert=self.view.experts[b][o],frozen=frozen,buffers=self.view.buffers[b][o],
                     body={n:theta[f'{b}/{o}/{n}'].detach().clone() for n in frozen if n.startswith('backbone.')},
                     transform=None if self.view.input_transforms is None else self.view.input_transforms[b][o],
                     X=X.detach().clone(),coefficient=self.view.coefficients[b,o],normalization=self.view.normalization,
                     anchor_weights=None if wa is None else wa.detach().clone(),
                     design_weights=None if wd is None else wd.detach().reshape(len(X),3,32).clone())
            try: return pickle.dumps(p, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as exc: raise TypeError('explicit member serialization failed; actual source adapter requires separate review') from exc
        order = [(b,o) for b in range(3) for o in range(19)]
        # Only workers-sized outstanding payloads; submit after RAM recheck.
        pending = {}; result = []
        for i,(b,o) in enumerate(order):
            if i >= self.workers:
                prior = pending.pop(i-self.workers).result(); result.append(prior); self.worker_threads.append(prior[3])
            # Resident workers are already reflected in available RAM; avoid
            # charging their budget again. Retain a 64MiB payload margin.
            if free_memory() < RESERVE + 64 * 1024 ** 2:
                for future in pending.values(): future.cancel()
                raise RuntimeError('DEFER: RAM admission changed; no partial geometry returned')
            pending[i] = self.pool.submit(member_job, payload(b,o))
            self.active.append(pending[i])
        for i in sorted(pending):
            prior = pending[i].result(); result.append(prior); self.worker_threads.append(prior[3])
        return result

    def components(self, theta, X):
        results = self._jobs(theta,X)
        fixed = self.view.fixed_time(X); anchors=[]; responses=[]
        for b in range(3):
            anchor = fixed[:,b].to(torch.float64); raw = torch.zeros((len(X),32),dtype=torch.float64)
            for o in range(19):
                value,tangent,_,_ = results[b*19+o]; c=self.view.coefficients[b,o].to(torch.float64)
                anchor=anchor+c*value; raw=raw+c*tangent
            anchors.append(anchor); responses.append(raw)
        return torch.stack(anchors,1),torch.stack(responses,1)

    def view_geometry(self, theta, X):
        norm=self.view.normalization
        if norm is None: raise ValueError('fixed normalization missing')
        a,r=self.components(theta,X)
        return a.mean(1),(norm['mean_time']*r/norm['rms']/3).reshape(len(X),96)

    def geometry_vjp(self, theta, X, wa, wd):
        if self.view.normalization is None: raise ValueError('fixed normalization missing')
        result={n:torch.zeros_like(t) for n,t in theta.items()}
        for _,_,gradient,_ in self._jobs(theta,X,wa,wd):
            for n,g in gradient.items(): result[n]=result[n]+g
        return result
