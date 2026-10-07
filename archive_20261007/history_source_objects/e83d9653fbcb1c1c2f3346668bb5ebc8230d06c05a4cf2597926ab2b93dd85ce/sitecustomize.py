"""Audit-only Python guard. Does not provide OS/container-level isolation."""
import json, os, sys, threading, time
_root=os.path.normcase(os.path.abspath(os.environ['COLD_AUDIT_ROOT']))
_allowed=[_root,os.path.normcase(os.path.abspath(os.environ['AUDIT_VENV']))]
_prefixes=[os.path.normcase(r'D:\AI+钢铁'),os.path.normcase(r'C:\Users\huani\.codex\worktrees')]
_local=threading.local()
def _outside(value):
    if not isinstance(value,(str,bytes,os.PathLike)):
        return False
    p=os.path.normcase(os.path.abspath(os.fsdecode(value)))
    return any(p.startswith(q) for q in _prefixes) and not any(p==a or p.startswith(a+os.sep) for a in _allowed)
def _record(event,value):
    if getattr(_local,'logging',False): return
    _local.logging=True
    try:
        with open(os.path.join(_root,'evidence','isolation_events.jsonl'),'a',encoding='utf-8') as f:
            f.write(json.dumps({'time':time.time(),'pid':os.getpid(),'event':event,'path':str(value)},ensure_ascii=False)+'\n')
    finally:
        _local.logging=False
def _audit(event,args):
    if event=='open' and _outside(args[0]):
        _record('denied_external_open',args[0])
        raise PermissionError('Old steel workspace is not accessible during this audit: '+str(args[0]))
    if event in ('os.scandir','os.listdir') and args and _outside(args[0]):
        _record('absent_external_listing',args[0])
        raise FileNotFoundError('Old workspace is absent during this audit')
    if event in ('socket.connect','socket.getaddrinfo'):
        _record('denied_network',args)
        raise PermissionError('Network is disabled during model reproduction')
sys.addaudithook(_audit)
_stat,_lstat=os.stat,os.lstat
def _isolated_stat(path,*args,**kwargs):
    if _outside(path):
        _record('absent_external_stat',path)
        raise FileNotFoundError(2,'Old workspace absent in audit',path)
    return _stat(path,*args,**kwargs)
def _isolated_lstat(path,*args,**kwargs):
    if _outside(path):
        _record('absent_external_lstat',path)
        raise FileNotFoundError(2,'Old workspace absent in audit',path)
    return _lstat(path,*args,**kwargs)
os.stat,os.lstat=_isolated_stat,_isolated_lstat
_record('guard_active',sys.argv)

# Independent inference-only guard; applies to package-defined train paths.
def _no_training_profile(frame,event,arg):
    if event=='call' and frame.f_code.co_name in {'fit','fit_predict','_stage','read_train','train'} and os.path.normcase(os.path.abspath(frame.f_code.co_filename)).startswith(os.path.join(_root,'unpacked')):
        _record('denied_training_call',frame.f_code.co_filename+':'+frame.f_code.co_name)
        raise RuntimeError('Training call forbidden during parameter-only verification')
    return _no_training_profile
sys.setprofile(_no_training_profile)
