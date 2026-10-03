"""Stdlib-only global cold execution lock owned by the actual child handle."""
import pathlib,os
class ExecutionBusy(RuntimeError):pass
class HeldExecution:
    def __init__(self,file):self.file=file
    def close(self):
        if self.file is None:return
        f=self.file;self.file=None;f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_UN)
        f.close()
def acquire(home):
    f=(pathlib.Path(home)/'GLOBAL_COLD_EXECUTION_MUTEX.bin').open('a+b')
    if f.tell()==0:f.write(b'0');f.flush()
    f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close();raise ExecutionBusy('Another cold child holds kernel execution mutex')
    return HeldExecution(f)
