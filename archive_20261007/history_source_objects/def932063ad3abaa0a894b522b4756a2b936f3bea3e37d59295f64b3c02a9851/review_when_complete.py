"""One finite post-training audit; never restart training or rent anything."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import psutil
from driver import ROOT,RROOT,PY,remote,transfer,sha,write,score_vector

def main():
    me=psutil.Process();write(ROOT/'REVIEW_DRIVER.json',dict(pid=me.pid,created=me.create_time(),exe=me.exe(),cmdline=me.cmdline()))
    started=time.monotonic()
    while not (ROOT/'COMPLETED.json').exists():
        if (ROOT/'CONTROLLER_FAILED.json').exists():
            write(ROOT/'REVIEW_BLOCKED.json',dict(reason='Controller failure; recorded workers untouched'));return
        if time.monotonic()-started>5*3600:
            write(ROOT/'REVIEW_BLOCKED.json',dict(reason='Finite review deadline; workers untouched'));return
        time.sleep(12)
    completed=json.loads((ROOT/'COMPLETED.json').read_text());freeze=json.loads((ROOT/'FREEZE.json').read_text())
    segments=[]
    for file in sorted((ROOT/'results').glob('*/RESULT.json')):
        r=json.loads(file.read_text());assert r['source_hashes']==freeze['source_hashes']
        segments.append(dict(out=RROOT+'/results/'+r['id'],result_sha256=sha(file)))
    assert segments
    plan=dict(source_hashes=freeze['source_hashes'],segments=segments,all_query_metrics_absent=True)
    write(ROOT/'AUDIT_PLAN.json',plan)
    transfer(ROOT/'AUDIT_PLAN.json',RROOT+'/AUDIT_PLAN.json')
    transfer(ROOT/'audit_saved_gpu.py',RROOT+'/audit_saved_gpu.py')
    command=f'''import subprocess,json,pathlib
root=pathlib.Path({RROOT!r})
if (root/'audit/AUDIT_DRIVER.json').exists():raise RuntimeError('Recorded audit exists')
log=open(root/'audit.log','ab')
p=subprocess.Popen([{PY!r},'-B',str(root/'audit_saved_gpu.py'),'--plan',str(root/'AUDIT_PLAN.json')],
stdout=log,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
print(json.dumps(dict(pid=p.pid)))
'''
    launched=remote(command);write(ROOT/'AUDIT_LAUNCH.json',dict(**launched,source_sha256=sha(ROOT/'audit_saved_gpu.py')))
    while True:
        data=remote(f'''import json,pathlib
p=pathlib.Path({RROOT!r})/'audit'
data={{}}
for name in ['AUDIT_DRIVER.json','AUDIT_COMPLETED.json','AUDIT_FAILED.json']:
 if (p/name).exists():data[name]=json.loads((p/name).read_text())
print(json.dumps(data))
''')
        if 'AUDIT_DRIVER.json' in data:write(ROOT/'AUDIT_DRIVER.remote.json',data['AUDIT_DRIVER.json'])
        if 'AUDIT_FAILED.json' in data:
            write(ROOT/'AUDIT_FAILED.json',data['AUDIT_FAILED.json']);return
        if 'AUDIT_COMPLETED.json' in data:
            write(ROOT/'AUDIT_COMPLETED.json',data['AUDIT_COMPLETED.json']);break
        if time.monotonic()-started>5*3600:
            write(ROOT/'REVIEW_BLOCKED.json',dict(reason='Finite audit deadline; process untouched'));return
        time.sleep(12)
    lines=[]
    for name,chain in completed['chains'].items():
        points=chain['points']
        if not points:continue
        best=max(points,key=lambda p:p['score']);baseline=points[0]
        lines.append(dict(chain=name,status=chain['status'],completed_new_updates=chain['steps'],
            baseline=baseline,best_completed_point=best,
            best_gain_over_own_source=best['score']-baseline['score'],
            actual_policy_action=chain.get('last_decision')))
    write(ROOT/'AUTOMATED_REVIEW.json',dict(chains=lines,
        role='Saved-inference audit and metric summary awaiting root scientific interpretation',
        query_truth_uploaded=False,current_best_deployment_parent_beaten=False,
        matched_strong_parent_evidence_available=False,new_submission_zip=False,
        source_freeze_sha256=sha(ROOT/'FREEZE.json'),audit_sha256=sha(ROOT/'AUDIT_COMPLETED.json'),
        retrospective_history_acceptance_not_independent_future_policy_evidence=True,
        complete_DreamRSI_RRSI=False))
if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(ROOT/'REVIEW_FAILED.json',dict(traceback=traceback.format_exc(),training_not_restarted=True));raise
