"""Bounded read-only snapshot; filename must not shadow Python's inspect module."""
import json
import subprocess
from datetime import datetime,timezone
from pathlib import Path
import psutil
from driver import ROOT,remote,status,write
def main():
    d=json.loads((ROOT/'DRIVER.json').read_text())
    try:
        q=psutil.Process(d['pid'])
        identity=q.create_time()==d['created'] and q.exe()==d['exe'] and q.cmdline()==d['cmdline']
    except psutil.Error:identity=False
    state=json.loads((ROOT/'STATE.json').read_text())
    active={k:v for k,v in state['chains'].items() if v['status']=='running'}
    observed=status(active) if active else {}
    gpu=remote("import json,subprocess; print(json.dumps(dict(aggregate_gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True).strip())))")
    completed=(ROOT/'COMPLETED.json').exists()
    receipt=dict(captured_at_utc=datetime.now(timezone.utc).isoformat(),controller_identity_exact=identity,
        controller=d,state='finite_completed' if completed else state['state'],completed_marker_present=completed,
        actual_worker_count=sum(v.get('alive') is True for v in observed.values()),
        workers={k:dict(identity=v.get('identity'),alive=v.get('alive'),progress=v.get('progress'),
            result=v.get('result'),failed=v.get('failed')) for k,v in observed.items()},
        chain_status={k:v['status'] for k,v in state['chains'].items()},
        actual_feedback_counts={k:len(v['points']) for k,v in state['chains'].items()},**gpu)
    write(ROOT/'ROOT_LIVE_SNAPSHOT.json',receipt)
    print(json.dumps(dict(captured_at_utc=receipt['captured_at_utc'],
        controller_identity_exact=identity,state=receipt['state'],
        actual_worker_count=receipt['actual_worker_count'],aggregate_gpu=receipt['aggregate_gpu'],
        chain_status=receipt['chain_status'],actual_feedback_counts=receipt['actual_feedback_counts'],
        progress_steps={k:(v.get('progress') or {}).get('steps') for k,v in observed.items()},
        failure_count=sum(bool(v.get('failed')) for v in observed.values())),ensure_ascii=False))
if __name__=='__main__':main()
