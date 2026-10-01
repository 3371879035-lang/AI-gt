"""Finite local handoff after reviewed inner search; no LLM polling or training selection."""
import os,time,json,subprocess,traceback
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf-8')
def run():
    lock=ROOT/'HANDOFF_V15.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        write(ROOT/'HANDOFF_V15.json',dict(pid=os.getpid(),started_at=datetime.now().astimezone().isoformat(),maximum_wait_seconds=1800,training_choices_are_inner_only=True))
        end=time.monotonic()+1800
        while not (ROOT/'channel_outer_cache_v15/READY.json').exists():
            if (ROOT/'channel_outer_cache_v15/FAILED.json').exists():raise RuntimeError('Cache failed, preserve evidence')
            if time.monotonic()>end:raise TimeoutError('Finite handoff timeout, no process stopped')
            time.sleep(30)
        if not(ROOT/'CHANNEL_INNER_REVIEW.json').exists():raise RuntimeError('Supervisor review missing')
        stage=ROOT/'channel_verification_v15'
        if(stage/'SESSION.json').exists() or(stage/'DRIVER.json').exists():raise RuntimeError('Verification already initialized, refuse duplication')
        for mode in ('prepare','run'):
            subprocess.run([PYTHON,'-X','utf8','-B',str(stage/'verify.py'),mode],cwd=stage,check=True)
        write(ROOT/'HANDOFF_V15_COMPLETED.json',dict(completed_at=datetime.now().astimezone().isoformat(),verification_report_exists=(stage/'REPORT.json').exists(),awaiting_Codex_review=True))
    except Exception:write(ROOT/'HANDOFF_V15_FAILED.json',dict(traceback=traceback.format_exc()));raise
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':run()
