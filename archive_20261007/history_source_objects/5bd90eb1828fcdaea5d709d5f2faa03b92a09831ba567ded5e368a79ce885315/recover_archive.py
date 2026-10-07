"""Resume a hash-verified immutable remote archive into a NEW local file."""
from pathlib import Path
import datetime, hashlib, importlib.util, json, os, shutil, subprocess, sys
import psutil

HERE = Path(__file__).resolve().parent
OLD = Path('D:/AI+\u94a2\u94c1/research/cross_project_diagnosis_20261004/new_method_v1/session_recovery/closed_project.tar.gz')
TRANSPORT = Path('D:/AI+\u94a2\u94c1/research/gpu_breakthrough_20261003/remote.py')
REMOTE = '/home/ubuntu/ai_gt_gpu_recovery_20261004/closed_project.tar.gz'
SIZE = 660518311
SHA = '1e525d61ec0c4cc602371ad7592ec84838f5838d8e467c534ac085f4f627ed30'
PREFIX_SIZE = 507543552
PREFIX_SHA = '68230c2c5d3f1903df7a8585ceabb8f91a28266ebe2dfb87df09b5e1227bfbe8'
PART = HERE / 'closed_project_verified.tar.gz.part'
FINAL = HERE / 'closed_project_verified.tar.gz'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def write(name, value):
    p = HERE / name
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(p)

def identity(proc):
    return {'pid':proc.pid, 'create_time':proc.create_time(), 'exe':proc.exe(), 'cmdline':proc.cmdline()}

def main():
    write('RECOVERY_DRIVER.json', identity(psutil.Process(os.getpid())))
    if FINAL.exists():
        assert FINAL.stat().st_size == SIZE and digest(FINAL)==SHA
        print('already complete', flush=True); return
    assert not PART.exists(), 'Preserve partial transfer; explicit resume needed'
    assert OLD.stat().st_size == PREFIX_SIZE and digest(OLD)==PREFIX_SHA
    shutil.copyfile(OLD, PART)
    spec=importlib.util.spec_from_file_location('pinned_remote',TRANSPORT)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    # A previous independent prefix hash matched. Recheck remote size before read.
    source=("import pathlib,sys; p=pathlib.Path("+repr(REMOTE)+"); "
            "assert p.stat().st_size=="+str(SIZE)+"; f=p.open('rb'); f.seek("+str(PREFIX_SIZE)+"); "
            "import shutil; shutil.copyfileobj(f,sys.stdout.buffer,1048576)")
    command='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -c '+__import__('shlex').quote(source)
    with (HERE/'recovery_ssh.stderr').open('wb') as err:
        child=subprocess.Popen(['ssh',*module.SSH_OPTIONS,module.HOST,command],stdout=subprocess.PIPE,stderr=err)
        write('RECOVERY_SSH_DRIVER.json',identity(psutil.Process(child.pid)))
        try:
            n=PREFIX_SIZE; next_notice=n
            with PART.open('ab') as out:
                while True:
                    block=child.stdout.read(1024*1024)
                    if not block: break
                    out.write(block); n+=len(block)
                    assert n<=SIZE, 'Unexpected excess remote bytes'
                    if n>=next_notice:
                        out.flush()
                        write('RECOVERY_PROGRESS.json',{'bytes':n,'expected_bytes':SIZE,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
                        print('bytes',n,'/',SIZE,flush=True); next_notice=n+8*1024*1024
            code=child.wait()
            assert code==0, f'SSH return code {code}; preserve part'
        finally:
            if child.poll() is None: child.terminate(); child.wait(timeout=10)
    actual=digest(PART)
    assert PART.stat().st_size==SIZE and actual==SHA, (PART.stat().st_size,actual)
    PART.replace(FINAL)
    write('RECOVERY_COMPLETED.json',{'path':str(FINAL),'bytes':SIZE,'sha256':actual,'status':'verified_bytes_and_sha256','remote':REMOTE,'scientific_reaudit':False,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    print('COMPLETE',FINAL,actual,flush=True)

if __name__=='__main__':
    try: main()
    except BaseException as exc:
        write('RECOVERY_FAILED.json',{'error':repr(exc),'partial_retained':PART.exists()})
        raise
