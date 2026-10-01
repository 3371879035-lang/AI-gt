"""One finite handoff to an independently tested gauge-profile search."""
import os,time,json,subprocess,traceback
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf-8')
def run():
    lock=ROOT/'HANDOFF_V16.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        write(ROOT/'HANDOFF_V16.json',dict(pid=os.getpid(),started_at=datetime.now().astimezone().isoformat(),maximum_wait_seconds=1800,finite_new_hypothesis=True))
        end=time.monotonic()+1800
        while not(ROOT/'gauge_signature_cache_v16/READY.json').exists():
            if(ROOT/'gauge_signature_cache_v16/FAILED.json').exists():raise RuntimeError('Cache failed; preserve evidence')
            if time.monotonic()>end:raise TimeoutError('Finite wait expired, no process killed')
            time.sleep(30)
        stage=ROOT/'gauge_context_v16'
        if(stage/'SESSION.json').exists() or(stage/'DRIVER.json').exists():raise RuntimeError('Model stage already initialized; refuse duplication')
        for script,args in [('test_channel.py',[]),('check_actual_control.py',[]),('controller.py',['prepare']),('controller.py',['run'])]:
            subprocess.run([PYTHON,'-X','utf8','-B',str(stage/script),*args],cwd=stage,check=True)
        write(ROOT/'HANDOFF_V16_COMPLETED.json',dict(completed_at=datetime.now().astimezone().isoformat(),awaiting_Codex_feedback_review=True,source_model_report_exists=(stage/'REPORT.json').exists()))
    except Exception:write(ROOT/'HANDOFF_V16_FAILED.json',dict(traceback=traceback.format_exc()));raise
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':run()
