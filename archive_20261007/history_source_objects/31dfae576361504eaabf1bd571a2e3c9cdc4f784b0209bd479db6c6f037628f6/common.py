"""Task-local records and finite, offline execution utilities."""
from pathlib import Path
import hashlib,json,os,socket
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)
def offline(*a,**k):raise RuntimeError('External model/network services forbidden')
def block_network():
    socket.socket.connect=offline;socket.create_connection=offline;socket.getaddrinfo=offline
