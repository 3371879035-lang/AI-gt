"""Evidence and process identities for the finite full-data export batch."""
import hashlib,json,os,socket,time
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.partial')
    q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(q,p)
def identity(pid):
    p=psutil.Process(pid)
    return dict(pid=pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())
def alive(r):
    try:return identity(r['pid'])==r and psutil.Process(r['pid']).is_running()
    except (psutil.NoSuchProcess,psutil.AccessDenied):return False
def offline(*a,**k):raise RuntimeError('Network forbidden in training/inference')
def block_network():
    socket.socket.connect=offline;socket.create_connection=offline;socket.getaddrinfo=offline
def checked_load(p,h):
    import numpy as np
    if sha(p)!=h:raise ValueError('Input hash mismatch: '+str(p))
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
