"""Hash-bound resident source factory. No checkpoint, data, or target readers.

Source IDs resolve only to this literal reviewed inventory. Dynamic classes
are reconstructed inside assigned one-thread children, never pickled.
"""
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import pickle
import types

import torch
import parallel_geometry as pg

HERE=pathlib.Path(__file__).resolve().parent
CANONICAL=HERE.parent.parent/'service_objective/sources'
INVENTORY={
    'canonical_distribution':(CANONICAL/'canonical_distribution.py','a73f0569aa44fcb9d3273301dd01525d4817e676ffaf544474aadcea8a2cc170'),
    'pool_distribution':(CANONICAL/'pool_distribution.py','24742f66dd3e40fe85d28218e8062f55a86b74c9501bc0602247bec6cdbf6f49'),
    'synthetic_dynamic_fixture':(HERE/'dynamic_fixture.py','691a5ba9c0889b9f316bb79be8e95dedaabeeb64293863b6f807e339348a6b64'),
}


def tensor_hash(tensors):
    h=hashlib.sha256()
    for n,t in sorted(tensors.items()):
        if t.device.type!='cpu':raise ValueError('CPU tensors required')
        v=t.detach().contiguous()
        h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(list(v.shape)).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()


def bound_source(source_id):
    if source_id not in INVENTORY:raise ValueError('source ID is not in reviewed literal inventory')
    path,digest=INVENTORY[source_id]
    text=path.read_bytes()
    if hashlib.sha256(text).hexdigest()!=digest:raise ValueError('reviewed source hash changed')
    return text,digest


def descriptor_hash(d):
    scalar={k:d[k] for k in ('branch','ordinal','source_id','source_sha256','recipe','seed','names','dtype','columns')}
    h=hashlib.sha256(json.dumps(scalar,sort_keys=True,separators=(',',':')).encode())
    h.update(tensor_hash(d['frozen']).encode());h.update(tensor_hash(d['buffers']).encode())
    h.update(tensor_hash({'center':d['center'],'scale':d['scale'],'coefficient':d['coefficient']}).encode())
    return h.hexdigest()


def make_descriptors(view,recipes,seeds,names,source_ids):
    """Caller supplies explicit metadata; never opens original checkpoint files."""
    result=[]
    for b in range(3):
        for o in range(19):
            sid=source_ids[b][o];_,digest=bound_source(sid)
            recipe=recipes[b][o];features=recipe.get('input_features')
            if not features or any(n not in names for n in features):raise ValueError('explicit input feature order')
            transform=None if view.input_transforms is None else view.input_transforms[b][o]
            dtype=next(iter(view.frozen[b][o].values())).dtype
            if transform is None:
                columns=list(range(len(names)));center=torch.zeros(len(names),dtype=torch.float64);scale=torch.ones(len(names),dtype=torch.float64)
                if features!=list(names):raise ValueError('untransformed explicit feature order')
            else:
                # FrozenInputTransform's pure tensor specification, no callable
                # serialization and no arbitrary transform execution in child.
                if not all(hasattr(transform,n) for n in ('columns','center','scale','dtype')):raise TypeError('unsupported input transform')
                columns=list(transform.columns);center=transform.center.detach().clone();scale=transform.scale.detach().clone()
                if columns!=[names.index(n) for n in features] or transform.dtype!=dtype:raise ValueError('transform feature/dtype mismatch')
            d=dict(branch=b,ordinal=o,source_id=sid,source_sha256=digest,recipe=dict(recipe),seed=int(seeds[b][o]),names=list(names),dtype=str(dtype),columns=columns,center=center,scale=scale,
                   frozen={n:t.detach().clone() for n,t in view.frozen[b][o].items()},buffers={n:t.detach().clone() for n,t in view.buffers[b][o].items()},coefficient=view.coefficients[b,o].detach().clone())
            d['descriptor_sha256']=descriptor_hash(d);result.append(d)
    return result


def initialize_resident(snapshot,digest,descriptor_blob):
    if len(descriptor_blob)>64*1024**2:raise ValueError('resident descriptor serialization exceeds64MiB budget')
    pg.worker_init(snapshot,digest)
    global residents,source_modules,reconstruction_count,revision_updates
    residents={};source_modules={};reconstruction_count=0;revision_updates=0
    required={'branch','ordinal','source_id','source_sha256','recipe','seed','names','dtype','columns','center','scale','frozen','buffers','coefficient','descriptor_sha256'}
    for d in pickle.loads(descriptor_blob):
        if set(d)!=required:raise ValueError('strict architecture-only descriptor schema')
        if descriptor_hash(d)!=d['descriptor_sha256']:raise ValueError('descriptor tensor/metadata hash mismatch')
        source,digest=bound_source(d['source_id'])
        if digest!=d['source_sha256']:raise ValueError('source binding mismatch')
        if d['source_id'] not in source_modules:
            module=types.ModuleType('_resident_'+d['source_id']);exec(compile(source,str(INVENTORY[d['source_id']][0]),'exec'),module.__dict__)
            source_modules[d['source_id']]=module
        module=source_modules[d['source_id']]
        recipe=module.validate_recipe(d['recipe'])
        if recipe['input_features']!=[d['names'][i] for i in d['columns']]:raise ValueError('factory feature order')
        import numpy as np
        model=module._model(len(d['columns']),np.ones((2,2)),[1],recipe,d['seed'])
        dtype={'torch.float32':torch.float32,'torch.float64':torch.float64}.get(d['dtype'])
        if dtype is None:raise TypeError('unsupported actual expert dtype')
        model=model.to(dtype=dtype).eval()
        parameters=dict(model.named_parameters());buffers=dict(model.named_buffers())
        for expected,provided in ((parameters,d['frozen']),(buffers,d['buffers'])):
            if set(expected)!=set(provided):raise ValueError('factory named tensor whitelist mismatch')
            if any(expected[n].shape!=provided[n].shape or expected[n].dtype!=provided[n].dtype for n in expected):raise ValueError('factory tensor shape/dtype mismatch')
        if not all(torch.isfinite(t).all() for t in [*d['frozen'].values(),*d['buffers'].values(),d['center'],d['scale']]) or (d['scale']<=0).any():raise ValueError('finite explicit factory state')
        model.load_state_dict({**d['frozen'],**d['buffers']},strict=True)
        residents[(d['branch'],d['ordinal'])]=dict(descriptor=d,expert=model,revision=None,body=None)
        reconstruction_count+=1
    memory=pg.process_memory()
    if max(memory.get('working_set_bytes',0),memory.get('private_bytes',0))>pg.WORKER_BUDGET:raise RuntimeError('resident initialization exceeded640MiB child budget')
    if pg.free_memory()<pg.RESERVE:raise RuntimeError('DEFER: resident initialization reserve fell below5GiB')


def resident_job(blob):
    global revision_updates
    if pg.free_memory()<pg.RESERVE:raise RuntimeError('DEFER: child geometry reserve below5GiB')
    p=pickle.loads(blob)
    expected={'branch','ordinal','descriptor_sha256','body_revision','body','X','normalization','anchor_weights','design_weights'}
    if set(p)!=expected:raise ValueError('strict no-label geometry job schema')
    key=(p['branch'],p['ordinal'])
    if key not in residents:raise ValueError('member not assigned to this child')
    r=residents[key];d=r['descriptor']
    if p['descriptor_sha256']!=d['descriptor_sha256']:raise ValueError('resident member descriptor changed')
    if set(p['body'])!={n for n in d['frozen'] if n.startswith('backbone.')}:raise ValueError('resident BODY whitelist')
    if tensor_hash(p['body'])!=p['body_revision']:raise ValueError('BODY revision hash mismatch')
    if any(p['body'][n].shape!=d['frozen'][n].shape or p['body'][n].dtype!=d['frozen'][n].dtype for n in p['body']):raise ValueError('BODY shape/dtype mismatch')
    if r['revision']!=p['body_revision']:
        r['body']={n:t.detach().clone() for n,t in p['body'].items()};r['revision']=p['body_revision'];revision_updates+=1
    dtype={'torch.float32':torch.float32,'torch.float64':torch.float64}[d['dtype']]
    # Transform is identical to actual_loader.FrozenInputTransform; factory has
    # no labels, fixed baseline, checkpoints, or data paths in its payload.
    inputs=((p['X'][:,d['columns']].to(torch.float64)-d['center'])/d['scale']).to(dtype)
    payload=dict(branch=key[0],ordinal=key[1],expert=r['expert'],frozen=d['frozen'],buffers=d['buffers'],body=r['body'],transform=None,X=inputs,coefficient=d['coefficient'],normalization=p['normalization'],anchor_weights=p['anchor_weights'],design_weights=p['design_weights'])
    result=pg.member_compute(payload)
    memory=pg.process_memory()
    if max(memory.get('working_set_bytes',0),memory.get('private_bytes',0))>pg.WORKER_BUDGET:raise RuntimeError('resident graph exceeded640MiB child budget')
    if pg.free_memory()<pg.RESERVE:raise RuntimeError('DEFER: child geometry reserve below5GiB')
    return result


def resident_status():
    return dict(pid=os.getpid(),members=len(residents),reconstructions=reconstruction_count,revision_updates=revision_updates,sources=sorted(source_modules),memory=pg.worker_memory())


class SourceParallelGeometry(pg.ParallelGeometry):
    def __init__(self,view,descriptors,snapshot,digest,workers=2):
        if workers>2:raise ValueError('reviewed maximum two children')
        super().__init__(view,snapshot,digest,workers)
        if [(d['branch'],d['ordinal']) for d in descriptors]!=[(b,o) for b in range(3) for o in range(19)]:raise ValueError('complete canonical57 descriptors')
        self.descriptors=descriptors;self.pools=[]

    def __enter__(self):
        self.workers=pg.admit(self.requested)
        keys=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE')
        self.previous_env={k:os.environ.get(k) for k in keys}
        for k in keys:os.environ[k]='1'
        try:
            for w in range(self.workers):
                assigned=self.descriptors[w::self.workers]
                pool=cf.ProcessPoolExecutor(1,mp_context=mp.get_context('spawn'),initializer=initialize_resident,initargs=(self.snapshot,self.digest,pickle.dumps(assigned,protocol=pickle.HIGHEST_PROTOCOL)))
                self.pools.append(pool)
            self.pool=True
            return self
        except BaseException:self.__exit__(None,None,None);raise

    def __exit__(self,*args):
        for pool in self.pools:pool.shutdown(wait=True,cancel_futures=True)
        for k,v in self.previous_env.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v
        self.pool=None

    def _jobs_unchecked(self,theta,X,wa=None,wd=None):
        if not self.pool:raise RuntimeError('explicit resident pool context required')
        if set(theta)!=set(self.view.body_keys):raise ValueError('mutable BODY whitelist')
        if X.device.type!='cpu':raise ValueError('CPU only')
        pending={};result=[]
        for i,d in enumerate(self.descriptors):
            if i>=self.workers:
                prior=pending.pop(i-self.workers).result();result.append(prior);self.worker_threads.append(prior[3])
            if pg.free_memory()<pg.RESERVE+64*1024**2:raise RuntimeError('DEFER: resident job RAM admission changed')
            b,o=d['branch'],d['ordinal'];body={n:theta[f'{b}/{o}/{n}'].detach().clone() for n in d['frozen'] if n.startswith('backbone.')}
            p=dict(branch=b,ordinal=o,descriptor_sha256=d['descriptor_sha256'],body_revision=tensor_hash(body),body=body,X=X.detach().clone(),normalization=self.view.normalization,
                   anchor_weights=None if wa is None else wa.detach().clone(),design_weights=None if wd is None else wd.detach().reshape(len(X),3,32).clone())
            future=self.pools[i%self.workers].submit(resident_job,pickle.dumps(p,protocol=pickle.HIGHEST_PROTOCOL));pending[i]=future;self.active.append(future)
        for i in sorted(pending):
            prior=pending[i].result();result.append(prior);self.worker_threads.append(prior[3])
        return result

    def status(self):return [pool.submit(resident_status).result() for pool in self.pools]
