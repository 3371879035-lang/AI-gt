"""Isolated offline evidence utilities for the T2-anchored discovery session."""
from pathlib import Path
import hashlib,json,os,socket
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.partial')
    q.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(q,p)
def offline(*a,**k):raise RuntimeError('External network forbidden in training/inference')
def block_network():
    socket.socket.connect=offline;socket.create_connection=offline;socket.getaddrinfo=offline
def disjoint(a,b):
    import numpy as np
    if np.intersect1d(a,b).size:raise ValueError('FIT/query overlap')
