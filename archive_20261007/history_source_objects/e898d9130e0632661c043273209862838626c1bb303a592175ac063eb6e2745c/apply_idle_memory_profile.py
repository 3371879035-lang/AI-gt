"""Safely reload own idle daemon with a conservative new module memory profile."""
from pathlib import Path
from datetime import datetime,timezone
import os, subprocess, time
import psutil
from controller import read,save,snapshot,owned_alive
ROOT=Path(__file__).resolve().parent

def main():
    settings=read(ROOT/'SETTINGS.json');key='dataaware_median_mlp.py'
    if settings.get('worker_memory_estimates_gb',{}).get(key)==1.4:
        print('Profile already recorded; no restart requested');return
    s=snapshot();v=read(ROOT/'controller.json')
    if not s['controller_alive'] or s['counts']['running'] or s['counts']['queued']:
        raise RuntimeError('Profile reload requires exactly own verified idle controller and empty queue')
    assert owned_alive(v) and v['cmdline']==[r'D:\python\python.exe','-X','utf8','-B',str(ROOT/'runner.py'),'daemon']
    assert datetime.now(timezone.utc)<datetime.fromisoformat(settings['dispatch_deadline_utc'])
    settings.setdefault('worker_memory_estimates_gb',{})[key]=1.4
    # Existing daemon holds its initial SETTINGS in memory. Change only our idle
    # controller, never workers or another AI; otherwise the profile would be inert.
    save(ROOT/'SETTINGS.json',settings)
    p=psutil.Process(v['pid']);assert owned_alive(v)
    p.terminate();p.wait(timeout=15);assert not owned_alive(v)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    with (ROOT/'logs/controller.log').open('ab') as log:
        proc=subprocess.Popen(v['cmdline'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    for _ in range(30):
        current=read(ROOT/'controller.json',{})
        if current.get('pid')==proc.pid and owned_alive(current):break
        if proc.poll() is not None:raise RuntimeError('Owned controller restart failed; inspect controller.log')
        time.sleep(.1)
    else:raise RuntimeError('New own controller identity not registered')
    record=dict(time=datetime.now(timezone.utc).isoformat(),reason='New independent graph conservative1.4GB estimate must govern admission; old daemon SETTINGS was latched.',
        old_controller=v,new_controller=current,old_was_idle=True,own_workers_stopped=False,
        other_AI_processes_modified=False,profile_module=key,profile_gb=1.4,
        fixed_concurrency=False,available_CPU_RAM_capacity_still_dynamic=True)
    save(ROOT/'reviews/IDLE_CONTROLLER_MEMORY_PROFILE_RELOAD.json',record)
    print({'status':'OWN_IDLE_CONTROLLER_PROFILE_RELOADED','pid':current['pid'],'profile_gb':1.4,'other_processes_modified':False})

if __name__=='__main__':main()
