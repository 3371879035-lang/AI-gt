"""Finite three-job root-reviewed blind transfer diagnostic; no exploration."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, subprocess, sys, time
PYTHON=Path('D:/python/python.exe')
ROOT=Path('D:/AI+钢铁/research/overnight_breakthrough_20261003')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,required=True);parser.add_argument('--expected-freeze-sha256',required=True);parser.add_argument('--expected-driver-sha256',required=True);a=parser.parse_args()
    d=a.directory.resolve();assert d.is_relative_to(ROOT) and sha(__file__)==a.expected_driver_sha256
    f=read(d/'OUTER_FREEZE.json');assert sha(d/'OUTER_FREEZE.json')==a.expected_freeze_sha256 and len(f['jobs'])==3
    sp=Path(read(f['worker_session'])['snapshot']);spec=importlib.util.spec_from_file_location('rg',sp/'resource_gate.py');rg=importlib.util.module_from_spec(spec);spec.loader.exec_module(rg)
    assert not any((d/name).exists() for name in ('DRIVER.json','COMPLETED.json','DRIVER_FAILED.json'))
    owner=rg.identity();rg.save(d/'DRIVER.json',owner);rg.save(d/'LAUNCH_SOURCE_BINDING.json',dict(driver_sha256=a.expected_driver_sha256,freeze_sha256=a.expected_freeze_sha256,scope='Three frozen blind transfer diagnostics only; no new exploration reward or full export.'))
    # This is a distinct new owner of a completed stage's resource registry.
    # Preserve the old LIVE and require its recorded driver to be dead before
    # claiming the alias. Frozen legacy source and results are never changed.
    alias=ROOT/'orchestration/deep_v2_run/LIVE.json'
    previous=alias.parent
    assert (previous/'COMPLETED.json').exists() and rg.alive(read(previous/'DRIVER.json')) is False
    preserved=previous/'LIVE_before_recovery_blind_transfer.json'
    if alias.exists() and not preserved.exists():preserved.write_bytes(alias.read_bytes())
    paths=rg.DEFAULT_STATES+[d/'LIVE.json'];running={};completed=[];processes={};handles={};queue=list(f['jobs'])
    def save_live():
        record=dict(at=time.time(),running=running,completed=completed,queued=len(queue),model_training=bool(running),query_truth_read_by_worker=False,registry_owner='representation_bridge_v1/blind_transfer_v1',owner_driver=owner,actual_live_path=str(d/'LIVE.json'))
        rg.save(d/'LIVE.json',record);rg.save(alias,record)
    def verify_job(j):
        assert read(d/'jobs'/(j['id']+'.json'))==j and sha(j['data'])==j['data_sha256']
        assert j['stage']=='outer' and j['parent_checkpoint'] is None and j['config']['id']=='R_abs0_bypass0'
        assert j['target_steps'] in (4096,2560,10240)
        for name,h in j['sources'].items():assert sha(Path(j['snapshot'])/name)==h
        assert not any(k in j for k in ('query_y','selection_y','outer_y','metric_truth'))
    try:
        for j in queue:verify_job(j);assert not (Path(j['out'])/'RESULT.json').exists()
        save_live()
        while queue or processes:
            for key,p in list(processes.items()):
                status=p.poll()
                if status is None:continue
                handles.pop(key).close();processes.pop(key);running.pop(key)
                if status:raise RuntimeError('Blind worker failed '+key+' exit '+str(status))
                j=next(j for j in f['jobs'] if j['id']==key);assert (Path(j['out'])/'RESULT.json').exists();completed.append(key);save_live()
            if queue:
                with rg.start_lock(owner) as locked:
                    if locked:
                        resources=rg.resource_snapshot(paths)
                        if resources['start_allowed']:
                            j=queue.pop(0);verify_job(j);jp=d/'jobs'/(j['id']+'.json');h=(d/(j['id']+'.log')).open('ab')
                            cmd=[str(PYTHON),'-X','utf8','-B',str(sp/'worker.py'),'--job',str(jp)]
                            p=subprocess.Popen(cmd,stdout=h,stderr=subprocess.STDOUT,cwd=str(ROOT),creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                            import psutil
                            q=psutil.Process(p.pid);ident=dict(pid=q.pid,created=q.create_time(),exe=q.exe(),cmdline=q.cmdline());assert ident['cmdline']==cmd
                            running[j['id']]=ident;processes[j['id']]=p;handles[j['id']]=h;save_live()
            if queue or processes:time.sleep(.5)
        assert len(completed)==3
        adapter=Path(f['adapter_source']);assert sha(adapter)==f['adapter_source_sha256']
        with (d/'independent_metric.log').open('ab') as log:
            subprocess.run([str(PYTHON),'-X','utf8','-B',str(adapter),'review','--directory',str(d)],check=True,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        review=read(d/'OUTER_REVIEW.json');assert review['outer_feedback_to_controller'] is False
        rg.save(d/'COMPLETED.json',dict(three_blind_refits_completed=True,source_and_artifact_gate_precedes_metric=True,outer_review_sha256=sha(d/'OUTER_REVIEW.json'),root_review_pending=True,full_export_authorized=False,official_score=None))
    except BaseException:
        import traceback
        rg.save(d/'DRIVER_FAILED.json',dict(traceback=traceback.format_exc(),completed=completed,recorded_remaining=running,other_processes_touched=False));raise
if __name__=='__main__':main()
