"""Immutable sources, blind capsules and completed-artifact gates."""
from pathlib import Path
import hashlib,json,importlib.util,os
from resource_gate import read,save,identity,alive
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def ids_sha(ids):return hashlib.sha256(json.dumps([str(v) for v in ids],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def array_sha(a):
    import numpy as np
    a=np.asarray(a)
    return hashlib.sha256(a.dtype.str.encode()+json.dumps(list(a.shape),separators=(',',':')).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def verify_sources(session):
    root=Path(session['snapshot']).resolve()
    for name,h in session['sources'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha(p)!=h:raise ValueError('Immutable source mismatch '+name)
def offline():
    import socket
    def deny(*a,**k):raise RuntimeError('This FIT-only cache stage has no network')
    socket.socket.connect=deny;socket.create_connection=deny
def capsule(job,session):
    import numpy as np
    from canonical_capsule import safe_dataset
    if sha(job['capsule'])!=job['capsule_sha256']:raise ValueError('Capsule changed')
    with np.load(job['capsule'],allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    safe_dataset(a,session['protocol'],session['dataset_sha256'])
    if fingerprint(a['fit_idx'].tolist())!=job['fit_indices_sha256'] or fingerprint(a['query_idx'].tolist())!=job['query_indices_sha256']:raise ValueError('Teacher role hash changed')
    return a
def completed_job(path,session):
    if str(Path(path)) not in session['job_sha256'] or sha(path)!=session['job_sha256'][str(Path(path))]:raise ValueError('Frozen job changed')
    job=read(path);out=Path(job['out']);r=read(out/'RESULT.json')
    if r['status']!='completed' or r['job_sha256']!=sha(path) or r['source_hashes']!=session['sources']:raise ValueError('Completed artifact source/job mismatch')
    if sha(job['capsule'])!=job['capsule_sha256']:raise ValueError('Completed capsule changed')
    pairs=['metadata','prediction']+(['weights'] if job['kind']=='member' else ['manifest','model_metadata','engine_prediction'])
    for key in pairs:
        p=Path(r[key+'_path']).resolve()
        if not p.is_relative_to(out.resolve()) or sha(p)!=r[key+'_sha256']:raise ValueError('Completed '+key+' artifact mismatch')
    if job['kind']=='canonical':
        manifest=read(r['manifest_path']);modelroot=Path(r['models_path'])
        for name,h in manifest['models'].items():
            if sha(modelroot/name)!=h:raise ValueError('Canonical saved model changed')
        for name,h in manifest['sources'].items():
            if sha(Path(session['snapshot'])/'canonical_source'/name)!=h:raise ValueError('Canonical source dependency changed')
    if not r['saved_forward_exact']:raise ValueError('Saved inference gate absent')
    return job,r
