"""Evidence utilities for a finite, offline, two-target structural search."""
from pathlib import Path
import hashlib,json,os,socket
import numpy as np
ROOT=Path(__file__).resolve().parent
PYTHON=Path('D:/python/python.exe')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.partial')
    t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def metric(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if y.shape!=p.shape or y.ndim!=2 or y.shape[1]!=2 or not np.isfinite(p).all():raise ValueError('Invalid score arrays')
    w=abs(y-p).sum(0)/abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))
def offline():
    def block(*a,**k):raise RuntimeError('Network forbidden')
    socket.socket.connect=block;socket.create_connection=block;socket.getaddrinfo=block
def identity(pid):
    import psutil
    p=psutil.Process(pid);return dict(pid=pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())
def alive(d):
    import psutil
    try:return identity(d['pid'])==d
    except (psutil.Error,OSError):return False
