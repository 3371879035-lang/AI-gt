"""Local coarse event handoff: no API calls and no duplicate training start."""
import json,os,subprocess,sys,time,traceback
from datetime import datetime
from pathlib import Path
import psutil

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text('utf-8'))
def write(p,d):
    p=Path(p);q=p.with_suffix('.partial');q.write_text(json.dumps(d,ensure_ascii=False,indent=2),'utf-8');os.replace(q,p)
def identity(pid):
    p=psutil.Process(pid);return dict(pid=pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())

def main():
    fd=os.open(ROOT/'HANDOFF.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'HANDOFF.json',dict(identity=identity(os.getpid()),started_at=datetime.now().astimezone().isoformat()))
    try:
        stage=ROOT/'task_context_v13';verify=ROOT/'task_verification_v13'
        # Finite local wait, supervised in 30-minute checks, does not consume API tokens.
        until=time.monotonic()+90*60
        while time.monotonic()<until:
            if (ROOT/'STOP').exists():return
            r=read(stage/'REPORT.json') if(stage/'REPORT.json').exists() else {}
            if r.get('status')=='TASK_CONTEXT_COMPLETED_NEEDS_SUPERVISOR':break
            if(stage/'FAILED.json').exists():raise RuntimeError('Inner driver failure; do not refit invalid choices')
            time.sleep(30)
        else:raise TimeoutError('Finite handoff budget reached; supervisor must review')
        if(verify/'SESSION.json').exists():raise RuntimeError('Verifier already prepared; inspect rather than duplicate')
        result=subprocess.run([sys.executable,'-X','utf8','-B',str(verify/'verify.py'),'prepare'],cwd=verify)
        if result.returncode:raise RuntimeError('Prepare failed, no verification launched')
        result=subprocess.run([sys.executable,'-X','utf8','-B',str(verify/'verify.py'),'run'],cwd=verify)
        if result.returncode:raise RuntimeError('Verifier failed; preserve evidence')
        write(ROOT/'HANDOFF_COMPLETED.json',dict(time=datetime.now().astimezone().isoformat(),phase='task_context_search_and_matched_refits_complete_requires_supervisor'))
    except Exception:write(ROOT/'HANDOFF_FAILED.json',dict(traceback=traceback.format_exc()));raise
    finally:(ROOT/'HANDOFF.lock').unlink(missing_ok=True)

if __name__=='__main__':main()
