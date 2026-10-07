"""Audit-only isolation: old steel workspaces are absent; external network denied."""
import json, os, sys, threading, time
_root = os.path.normcase(os.path.abspath(os.environ['COLD_AUDIT_ROOT']))
_prefix = os.path.normcase('D:\\AI+钢铁')
_runtime = os.path.normcase(os.path.abspath(os.environ['COLD_RUNTIME_ROOT']))
_local = threading.local()
def _path(value):
    if isinstance(value, (str, bytes, os.PathLike)):
        return os.path.normcase(os.path.abspath(os.fsdecode(value)))
    return None
def _outside(value):
    p = _path(value)
    return p is not None and p.startswith(_prefix) and not (p == _root or p.startswith(_root + os.sep) or p == _runtime or p.startswith(_runtime + os.sep))
def _record(event, value):
    if getattr(_local, 'logging', False):
        return
    _local.logging = True
    try:
        with open(os.path.join(_root, 'evidence', 'isolation_events.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps({'time':time.time(), 'pid':os.getpid(), 'event':event, 'path':str(value)}, ensure_ascii=False) + '\n')
    finally:
        _local.logging = False
def _audit(event, args):
    if event == 'open' and _outside(args[0]):
        _record('denied_external_open', args[0])
        raise PermissionError('Cold audit excludes original steel workspaces: ' + str(args[0]))
    if event in ('socket.connect', 'socket.getaddrinfo'):
        _record('denied_network', args)
        raise PermissionError('Network is disabled during reproduction')
sys.addaudithook(_audit)
_stat, _lstat = os.stat, os.lstat
def _isolated_stat(path, *args, **kwargs):
    if _outside(path):
        _record('absent_external_stat', path)
        raise FileNotFoundError(2, 'Old workspace absent in cold audit', path)
    return _stat(path, *args, **kwargs)
def _isolated_lstat(path, *args, **kwargs):
    if _outside(path):
        _record('absent_external_lstat', path)
        raise FileNotFoundError(2, 'Old workspace absent in cold audit', path)
    return _lstat(path, *args, **kwargs)
os.stat, os.lstat = _isolated_stat, _isolated_lstat
_record('guard_active', sys.argv)
