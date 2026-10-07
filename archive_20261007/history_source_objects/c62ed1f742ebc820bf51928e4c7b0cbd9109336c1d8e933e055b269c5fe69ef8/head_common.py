"""Separate unlabelled runtime and external metric routing contracts."""
from pathlib import Path
import os,json,hashlib,socket,time
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ids_sha(ids):return hashlib.sha256(json.dumps([str(v) for v in ids],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def check(path,expected):
    if sha(path)!=expected:raise ValueError('Bound artifact changed '+str(path))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if read(path)!=value:raise ValueError('Preserve differing existing evidence '+str(path))
        return
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.partial');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for attempt in range(5):
        try:tmp.replace(path);return
        except PermissionError:
            if attempt==4:raise
            time.sleep(.05)
def identity():
    import psutil
    p=psutil.Process(os.getpid());return dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())
def offline():
    def deny(*a,**k):raise RuntimeError('This FIT-only phase has no network')
    socket.socket.connect=deny;socket.create_connection=deny
def sources(session):
    root=Path(session['snapshot']).resolve()
    for name,h in session['sources'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('Source escaped frozen snapshot')
        check(path,h)
def packet(path,fields,exact=True):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        if (set(z.files)!=set(fields) if exact else not set(fields).issubset(z.files)):raise ValueError('Capsule fields mismatch '+str(path))
        return {k:z[k].copy() for k in fields}
def verify_cache(sessionpath,ready_path=None):
    p=Path(sessionpath).resolve();s=read(p);rp=Path(ready_path or p.with_name('READY.json'));r=read(rp)
    if s['schema']!='strict_W07_inner_nested_cache_v1' or r['schema']!='strict_calibrated_W07_inner_cache_ready_v1' or r['status']!='READY':raise ValueError('Wrong cache completion')
    if r['sources']!=s['sources'] or Path(r['session_path']).resolve()!=p:raise ValueError('Cache source/session contract mismatch')
    check(p,r['session_sha256']);sources(s)
    if any(r[k]!=378 for k in ('required_job_count','completed_job_count')) or any(r[k] is not True for k in ('all_required_jobs_complete','blind_artifact_gate_passed','inner_only')):raise ValueError('All378 blind jobs required')
    check(r['data_output_gate_path'],r['data_output_gate_sha256']);g=read(r['data_output_gate_path'])
    if g['passed'] is not True or g['sources']!=s['sources'] or g['session_sha256']!=sha(p) or g['labels_read_by_assembler'] is not False or g['outer_metrics_read'] is not False or len(g['folds'])!=3:raise ValueError('Cache output blind gate mismatch')
    return s,r,g
def verify_runtime(path):
    """No metric session, metric file, old label-containing context, or labels."""
    path=Path(path).resolve();s=read(path)
    if s['schema']!='C063_unlabelled_head_runtime_v2' or s['job_count']!=6 or s['no_query_targets_in_runtime'] is not True or s['completed_target_epochs']!=120:raise ValueError('Wrong six-job unlabelled runtime')
    forbidden={'metric_labels','selection_capsule','selection_y','query_y','outer_y','metric_session_path','matched_context_path'}
    if forbidden.intersection(s):raise ValueError('Metric routing/targets entered worker runtime')
    sources(s);check(s['cache_session_path'],s['cache_session_sha256']);check(s['cache_READY_path'],s['cache_READY_sha256'])
    c,_,_=verify_cache(s['cache_session_path'],s['cache_READY_path'])
    if c['sources']!=s['cache_sources']:raise ValueError('Frozen cache origin changed')
    check(s['engineering_gate_path'],s['engineering_gate_sha256']);g=read(s['engineering_gate_path'])
    if g['passed'] is not True or g['source_hashes']!=s['sources'] or g['cache_session_sha256']!=s['cache_session_sha256'] or g['query_truth_read'] is not False:raise ValueError('Head engineering blind gate mismatch')
    for binding in ('tiny','continuation'):check(s[binding+'_gate_path'],s[binding+'_gate_sha256'])
    for o in s['origins']:
        if 'context_path' in o or 'selection_y' in o:raise ValueError('Label context route in runtime origin')
        for stem in ('warm_checkpoint','warm_metadata','parent_metadata'):check(o[stem+'_path'],o[stem+'_sha256'])
    for jp,h in s['job_sha256'].items():check(jp,h)
    return s
def verify_metric_session(path):
    """Verify routing only; never open or hash metric label files here."""
    m=read(path)
    if m['schema']!='C063_external_inner_metric_v2' or len(m['jobs'])!=6 or set(m['metric_labels'])!={'dev0','dev1','dev2'}:raise ValueError('Wrong external inner metric allocation')
    check(m['training_session_path'],m['training_session_sha256']);s=verify_runtime(m['training_session_path'])
    if m['jobs']!=s['jobs'] or m['sources']!=s['sources']:raise ValueError('External metric runtime/source mismatch')
    for o in m['origins']:
        for stem in ('actual_control_RESULT','actual_control_model','actual_control_prediction','actual_control_curves'):check(o[stem+'_path'],o[stem+'_sha256'])
    return m
def verify_head_session(path):return verify_runtime(path)
