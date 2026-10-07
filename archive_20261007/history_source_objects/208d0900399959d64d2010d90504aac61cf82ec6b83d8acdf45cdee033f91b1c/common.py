"""Own-task immutable bindings and finite job utilities."""
from pathlib import Path
import os,json,hashlib,time,importlib.util

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fingerprint(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.partial')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for i in range(6):
        try:os.replace(t,p);return
        except PermissionError:
            if i==5:raise
            time.sleep(.05)
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def verify_sources(session):
    for name,h in session['sources'].items():
        if sha(Path(session['snapshot'])/name)!=h:raise ValueError('Frozen source changed: '+name)
def identity():
    import psutil
    p=psutil.Process(os.getpid())
    return dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())
def alive(record):
    import psutil
    try:
        p=psutil.Process(record['pid'])
        if abs(p.create_time()-record['created'])>1e-3:return False
        return p.is_running() and p.exe().lower()==record['exe'].lower() and p.cmdline()==record['cmdline']
    except (psutil.NoSuchProcess,psutil.AccessDenied):return False
def offline():
    import socket
    def denied(*args,**kwargs):raise RuntimeError('This local FIT worker has no network authorization')
    socket.create_connection=denied;socket.socket.connect=denied

