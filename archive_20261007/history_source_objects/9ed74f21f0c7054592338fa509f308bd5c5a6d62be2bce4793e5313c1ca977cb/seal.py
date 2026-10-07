"""Compact, complete selected-result archives with explicit deferred records."""
from pathlib import Path
import json
import hashlib
import shutil
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
STAGES={'r20':'structural_dream_20260927_r20_mechanisms','r21':'structural_dream_20260927_r21_interaction_attention'}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def copy(p,d):d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,d)

def main():
    counts={}
    for stage,folder in STAGES.items():
        group=HERE/'runs'/stage;ex=read(group/'EXECUTION.json')
        if ex['status']!='completed':raise ValueError('Unfinished group')
        for path,digest in ex['input_sha256'].items():
            if sha(REPO/path)!=digest:raise ValueError('Frozen input changed: '+path)
        actual={x['id'] for x in ex['execution']['results'] if x['status']=='completed'}
        expected={x['scheduler_job_id'] for p in ex['plans'] for x in p['job_provenance']}
        if actual!=expected:raise ValueError('Executed set differs from selected closure')
        outcomes=[]
        for fold in ('dev0','dev1'):
            run=HERE.parent/folder/'runs'/fold;sel=read(run/'SELECTED_JOBS.json');batch=read(run/'BATCH.json')
            bp=(run/'BATCH.json').relative_to(REPO).as_posix()
            selected={x['frozen_job_id'] for p in ex['plans'] for x in p['job_provenance'] if x['batch_path']==bp}
            if selected!=set(sel['job_ids']):raise ValueError('Actual dispatch/feedback subset differs')
            feedback=read(run/'FEEDBACK.json')
            if feedback['status']!='completed':raise ValueError('Incomplete selected feedback')
            for proposal in batch['jobs']:
                job=run/'jobs'/proposal['id']
                if proposal['id'] not in selected:
                    if job.exists():raise ValueError('Unselected job was executed')
                    continue
                z=read(job/'result.json')
                if z['status']!='completed' or z['proposal']!=proposal or sha(job/'prediction.npz')!=z['prediction_sha256']:
                    raise ValueError('Result contract changed')
                for name in ('result.json','prediction.npz'):
                    copy(job/name,HERE/'evidence'/stage/fold/'jobs'/proposal['id']/name)
                outcomes.append(z['status'])
            for name in ('PROTOCOL.json','BATCH.json','SELECTED_JOBS.json','FEEDBACK.json'):
                copy(run/name,HERE/'evidence'/stage/fold/name)
        for name in ('EXECUTION.json','PLAN.json','V5_BINDING.json'):
            copy(group/name,HERE/'evidence'/stage/name)
        for name in ('STATE.json','EVENTS.json'):
            copy(group/'scheduler'/name,HERE/'evidence'/stage/name)
        counts[stage]={'completed':len(outcomes)}
    files={p.relative_to(HERE).as_posix():sha(p) for p in (HERE/'evidence').rglob('*') if p.is_file()}
    obj=dict(status='verified',jobs=counts,files=files,official_pointer_sha256=sha(REPO/'CURRENT_BEST.json'),
        note='All selected jobs archived. Deferred proposals have no invented outcomes. Original large source snapshots remain local.')
    (HERE/'EVIDENCE_MANIFEST.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(counts,len(files))

if __name__=='__main__':main()
