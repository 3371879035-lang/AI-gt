"""Auditor-only: prohibit use of old steel workspaces and external networking."""
import os, sys
from pathlib import Path
AUDIT = os.path.normcase(os.path.abspath(os.environ['COLD_AUDIT_ROOT']))
def hook(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if path.startswith(os.path.normcase('D:\\AI+钢铁')) and not (path == AUDIT or path.startswith(AUDIT + os.sep)):
            raise PermissionError('COLD_AUDIT_EXTERNAL_STEEL_PATH_DENIED: ' + path)
    elif event in ('socket.connect', 'socket.getaddrinfo'):
        raise PermissionError('COLD_AUDIT_NETWORK_DENIED')
sys.addaudithook(hook)
