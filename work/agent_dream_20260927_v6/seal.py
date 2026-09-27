"""Archive every selected candidate/reference plus nested teacher provenance."""
from pathlib import Path
import json
import hashlib
import shutil
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
STAGE=HERE.parent/'structural_dream_20260927_r22_deployment_loss'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def copy(p,d):d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,d)
def main():
    group=HERE/'runs/r22';ex=read(group/'EXECUTION.json')
    if ex['status']!='completed':raise ValueError('Unfinished group')
    for path,digest in ex['input_sha256'].items():
        if sha(REPO/path)!=digest:raise ValueError('Frozen input changed: '+path)
    actual={x['id'] for x in ex['execution']['results'] if x['status']=='completed'}
    expected={x['scheduler_job_id'] for p in ex['plans'] for x in p['job_provenance']}
    if actual!=expected or len(actual)!=12:raise ValueError('Actual closure differs')
    for fold in ('dev0','dev1'):
        run=STAGE/'runs'/fold;batch=read(run/'BATCH.json');sel=read(run/'SELECTED_JOBS.json')
        if {j['id'] for j in batch['jobs']}!=set(sel['job_ids']):raise ValueError('Unexpected deferred job')
        if read(run/'FEEDBACK.json')['status']!='completed':raise ValueError('Incomplete feedback')
        for job in batch['jobs']:
            src=run/'jobs'/job['id'];z=read(src/'result.json')
            if z['status']!='completed' or z['proposal']!=job or sha(src/'prediction.npz')!=z['prediction_sha256']:
                raise ValueError('Result contract changed')
            for name in ('result.json','prediction.npz'):copy(src/name,HERE/'evidence'/fold/'jobs'/job['id']/name)
        for name in ('PROTOCOL.json','BATCH.json','SELECTED_JOBS.json','FEEDBACK.json'):
            copy(run/name,HERE/'evidence'/fold/name)
    for name in ('EXECUTION.json','PLAN.json','V5_BINDING.json'):
        copy(group/name,HERE/'evidence'/name)
    for name in ('STATE.json','EVENTS.json'):
        copy(group/'scheduler'/name,HERE/'evidence'/name)
    import teacher
    p,ph=teacher.checked_protocol(REPO)
    for job in p['jobs']:teacher.job_prediction(REPO,job,ph)
    root=HERE/'teachers'
    for name in ('PROTOCOL.json','BATCH.json'):copy(root/name,HERE/'evidence/teachers'/name)
    for folder in ('packs','jobs','queue'):
        for path in (root/folder).rglob('*'):
            if path.is_file():copy(path,HERE/'evidence/teachers'/path.relative_to(root))
    copy(root/'scheduler/STATE.json',HERE/'evidence/teachers/STATE.json')
    files={p.relative_to(HERE).as_posix():sha(p) for p in (HERE/'evidence').rglob('*') if p.is_file()}
    obj=dict(status='verified',candidate_reference_jobs=12,teacher_jobs=22,files=files,
        official_pointer_sha256=sha(REPO/'CURRENT_BEST.json'),
        note='All selected outcomes, nested teacher packs and source hashes retained. Large source snapshots/logs remain local.')
    (HERE/'EVIDENCE_MANIFEST.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Archived',len(files),'files; 12 student/reference and 22 teacher jobs.')
if __name__=='__main__':main()
